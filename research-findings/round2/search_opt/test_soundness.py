"""Rigorous soundness test for multi-ply unstoppable passer bounds under the DRAW rule."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

ROOT = Path("/Users/manthan/Desktop/ai-pawn-race")
OUT = ROOT / "research-findings" / "round2" / "search_opt"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))

import numpy as np
from numba import njit
import pawnrace as pr
import ai
import train

assert ai._ensure_numba_play_helpers()

_U64 = np.uint64
_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_RANK_2 = np.uint64(pr.RANK_2)
_RANK_6 = np.uint64(0xFF << 40)
_RANK_7 = np.uint64(pr.RANK_7)
_RANK_8 = np.uint64(pr.RANK_8)
_ABOVE = train._ABOVE_SAME_NP
_BELOW = train._BELOW_SAME_NP
_PASSED_BEHIND = train._PASSED_BEHIND_NP
_CONE = train._OWN_INTERCEPT_CONE_NP


@njit(inline="always")
def _flip64(x):
    return train._flip64(x)


@njit(inline="always")
def _sound_d2_win_nb(us, them):
    """Exact 3-ply forced win check (assuming _has_immediate_win(us, them) is False).

    If us has a pawn on rank 6 (bit rank index 5) with both squares ahead empty,
    then pushing it 1 square to rank 7 cannot be captured (no enemy pawns on rank 8)
    and cannot be blocked on rank 8 (already empty). Therefore it wins in EXACTLY
    3 plies iff, after that push:
      1. them has at least one legal move (no stalemate draw), AND
      2. them has no immediate promotion win on ply 2.
    Note: a single push creates no en passant square!
    """
    cand = us & _RANK_6
    if cand == _U64_0:
        return False
    occupied = us | them
    empty = _U64(0xFFFFFFFFFFFFFFFF) ^ occupied
    # Squares on rank 6 whose rank-7 and rank-8 squares are both empty.
    clear = cand & (empty >> _U64(8)) & (empty >> _U64(16))
    while clear:
        bit = clear & (_U64_0 - clear)
        clear ^= bit
        new_us = (us ^ bit) | (bit << _U64(8))
        c_us = _flip64(them)
        c_them = _flip64(new_us)
        if train._has_legal_move_nb(c_us, c_them, _U64_0) and not train._has_immediate_win_nb(c_us, c_them):
            return True
    return False


@njit(inline="always")
def _sound_multi_win_plies_nb(us, them):
    """Sound lower bound on unstoppable win (returns 0 if unproven, else exact/ub win plies 2*d-1).

    Assumes _has_immediate_win(us, them) is False.
    For d == 2: uses exact _sound_d2_win_nb (returns 3).
    For d >= 3: requires:
      1. us has a pawn P at sq with distance d (rank r, clear file ahead, no enemy pawn in cone).
      2. No enemy pawn can promote before us moves d times: opp_lb >= d.
      3. Non-stalemate guarantee: if us ONLY pushes P, then them has at least one pawn Q
         with NO pawn below Q on Q's file, NO us pawn in Q's passed-behind mask (wait: check
         whether P enters Q's passed-behind mask!), AND enough remaining ranks so Q cannot
         promote or run out of moves within d-1 plies!
         Specifically, if Q is at (qf, qr):
           - Q has no pawn (us or them) below it on file qf: (occupied & _BELOW[qsq]) == 0
           - No us pawn in _PASSED_BEHIND[qsq]: (us & _PASSED_BEHIND[qsq]) == 0
             (Note: since P is NOT in _OWN_INTERCEPT_CONE violation, wait: could P move UP into
             _PASSED_BEHIND[qsq]? Wait: _PASSED_BEHIND[qsq] is all ranks < qr on qf-1, qf, qf+1.
             Since P moves UP from rank r, P can only enter _PASSED_BEHIND[qsq] if P started on
             rank < qr and qf in {f-1, f, f+1}. If qf == f, then P blocks Q so (occupied & _BELOW[qsq]) != 0.
             If qf == f +/- 1 and r < qr, then Q IS in _OWN_INTERCEPT_CONE[P] because need_er = r + 1 + 0 = r + 1 <= qr!
             So Q CANNOT be attacked by P either! Thus P is NOT in _PASSED_BEHIND[qsq] at start AND
             never enters it!)
           - And Q will not run out of moves in d-1 plies: since Q has qr >= opp_lb >= d,
             even if Q double-steps on rank 7 (qr == 6 -> rank 4), after k <= d-1 moves:
               if qr == 6: max rank drops by 1 + (d-2) = d-1 -> after d-2 moves rank is 6 - 2 - (d-3) = 7 - d.
               Wait: since opp_lb >= d means 5 >= d -> d <= 5, after d-1 moves Q reaches at worst
               rank 6 - 2 - (d-2) = 6 - d >= 1 (still on board, i.e., if it double steps on move 1,
               after move 1 it's at rank 4 (idx 4), so it has 4 more moves before rank 0 -> total 5 moves).
               Wait: if them moves Q to rank 0 (promoting), that's impossible because opp_lb >= d > d-1!
               So for ALL k = 1 .. d-1, Q still has at least one legal move forward!
               Wait: could Q be captured by us? No, us only pushes P!
               Could Q capture a us pawn and get stuck? No, (us & _PASSED_BEHIND[qsq]) == 0 and P never enters it!
               Could another them pawn block Q? To enter file qf strictly below Q, it must capture a us pawn
               on file qf strictly below Q, which is impossible because (us & _BELOW[qsq]) == 0!
               WAIT A SECOND: what if another them pawn captures a us pawn onto file qf AT rank qr? Impossible, Q is there.
               What about en passant on move 1? If P double-steps from rank 2 on move 1, could Q capture P en passant?
               If Q is on rank 4 (idx 3) adjacent to P's file f, then er = 3 >= need_er = 1 + 1 + 0 = 2, so Q IS in P's cone!
               So P is never captured en passant either!
               Wait: what about us having a legal move? P always has a legal move!
    """
    if _sound_d2_win_nb(us, them):
        return np.int64(3)
    occupied = us | them
    own_best = 99
    bits = us
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = train._msb64(bit)
        if not (occupied & _ABOVE[sq]) and not (them & _CONE[sq]):
            rank = sq >> 3
            dist = 7 - rank
            if rank == 1:
                dist -= 1
            if dist < own_best:
                own_best = dist
    if own_best == 99 or own_best <= 2:
        # Note: if own_best <= 2 and _sound_d2_win_nb was False, then rank 6 pawn
        # was blocked or stalemated/lost on ply 2.
        return np.int64(0)
    # Check enemy fastest pawn (lower bound on moves to promote)
    opp_lb = 99
    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = train._msb64(bit)
        rank = sq >> 3
        dist = rank
        if rank == 6:
            dist -= 1
        if dist < opp_lb:
            opp_lb = dist
    if own_best > opp_lb:
        return np.int64(0)
    # Now verify them has a guaranteed non-stalemate safe pawn Q!
    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        qsq = train._msb64(bit)
        if not (occupied & _BELOW[qsq]) and not (us & _PASSED_BEHIND[qsq]):
            # Because opp_lb >= own_best, Q already has dist >= own_best moves before promotion.
            return np.int64(2 * own_best - 1)
    return np.int64(0)


def check_position(us: int, them: int, ep: int, memo: dict) -> tuple[bool, str]:
    if ai._has_immediate_win(us, them):
        return True, ""
    if us == 0 or not pr.has_legal_move(us, them, ep):
        return True, ""
    wp = int(_sound_multi_win_plies_nb(np.uint64(us), np.uint64(them)))
    if wp == 0:
        return True, ""
    exact = ai._exact_endgame_plies(us, them, ep, memo)
    if exact <= 0:
        return False, f"UNSOUND: wp={wp} but exact={exact}!"
    if wp == 3 and exact != 3:
        return False, f"NOT EXACT d2: wp=3 but exact={exact}!"
    if exact > wp:
        return False, f"OVERESTIMATED FAST WIN: wp={wp} but exact={exact}!"
    return True, ""


def main():
    rng = random.Random(12345)
    # Warmup
    _sound_multi_win_plies_nb(np.uint64(1 << 40), np.uint64(1 << 31))

    tested = 0
    fired = 0
    fired_d2 = 0
    fired_multi = 0
    failures = 0

    # 1. Crafted stalemate & race traps
    traps = [
        # us on a6, them on h3 (no legal move? no h3 can move)
        (1 << 40, 1 << 23, 0),
        # us on a6, them on b6 blocked by us on b5 (stalemate trap after a6-a7!)
        ((1 << 40) | (1 << 33), 1 << 41, 0),
        # us on a6, them on h2 (enemy promotes in 1 ply!)
        (1 << 40, 1 << 15, 0),
        # us on a6, them on h2 blocked by us on h1 (no rank 1 pawns allowed, try h3 blocked by h2)
        ((1 << 40) | (1 << 15), 1 << 23, 0),
        # us on a5, them on b7 (in cone) + h7 (safe)
        (1 << 32, (1 << 49) | (1 << 55), 0),
        # us on a5, them on c6 + h7 (c6 blocked? no)
        (1 << 32, (1 << 42) | (1 << 55), 0),
        # us on a5, them on b4 (not in cone!) + b7 (blocked by us? no, b7 behind b4)
        (1 << 32, (1 << 25) | (1 << 49), 0),
        # us on a2 (double step), them on d7 + e6 (Wait: what about EP?)
        (1 << 8, (1 << 51) | (1 << 44), 0),
        # us on a2, them on b4 (EP threat? wait b4 is rank 4!) + h7
        (1 << 8, (1 << 25) | (1 << 55), 0),
        # Stalemate trap for d=3: us a5, d4; them c5 (blocked by c4? no), h5 blocked by us h4?
        ((1 << 32) | (1 << 27), (1 << 34) | (1 << 39), 0),
        # Defender tries to capture own safe pawn's blocker?
        # us a5, g3; them f4, h7 (h7 is safe? wait us g3 IS in _PASSED_BEHIND[h7]!)
        ((1 << 32) | (1 << 22), (1 << 29) | (1 << 55), 0),
        # Defender sacrifices safe pawn by capturing: us a5, g3; them h4 (can capture g3 -> g3, then blocked by g2!)
        ((1 << 32) | (1 << 22) | (1 << 14), (1 << 31), 0),
        # us a5, them a6 (same file behind passer!) -> NOT blocking a5
        (1 << 32, 1 << 40, 0),
        # Wait: us a5, them a7 (same file ahead) -> blocked
        (1 << 32, 1 << 48, 0),
        # us a5, g6; them g7 (blocked by g6), h7 (safe? NO! us g6 IS in _PASSED_BEHIND[h7]!)
        ((1 << 32) | (1 << 46), (1 << 54) | (1 << 55), 0),
        # us a5, g4; them g5, h7 (h7 can't capture g4, WAIT: h7 moves to h5 then h4 then captures g4? YES! us g4 is in _PASSED_BEHIND[h7]!)
        ((1 << 32) | (1 << 30), (1 << 38) | (1 << 55), 0),
        # En passant active! us a6, b5, them c5 (ep=c6)
        ((1 << 40) | (1 << 33), 1 << 34, 1 << 42),
    ]
    memo: dict[tuple[int, int, int], int] = {}
    for us, them, ep in traps:
        if us & them:
            continue
        ok, msg = check_position(us, them, ep, memo)
        tested += 1
        if not ok:
            print(f"TRAP FAIL: us={us:#x} them={them:#x} ep={ep:#x}: {msg}")
            failures += 1
        elif int(_sound_multi_win_plies_nb(np.uint64(us), np.uint64(them))) > 0 and not ai._has_immediate_win(us, them):
            fired += 1

    # 2. Random small endgames (<= 5 pawns total, quick exact solver)
    for trial in range(15000):
        nu = rng.randint(1, 3)
        nt = rng.randint(1, 2)
        if nu + nt > 5:
            nt = 5 - nu
        sqs = rng.sample(range(8, 56), nu + nt)
        us = 0
        them = 0
        for s in sqs[:nu]:
            us |= 1 << s
        for s in sqs[nu:]:
            them |= 1 << s
        ep = 0
        # Occasionally set a valid ep square on rank 6
        if rng.random() < 0.15:
            f = rng.randint(0, 7)
            r4_bit = 1 << (24 + f)
            r5_bit = 1 << (32 + f)
            r6_bit = 1 << (40 + f)
            if (them & r5_bit) and not ((us | them) & r6_bit) and not ((us | them) & (1 << (48 + f))):
                ep = r6_bit
        if us == 0 or not pr.has_legal_move(us, them, ep) or ai._has_immediate_win(us, them):
            continue
        wp = int(_sound_multi_win_plies_nb(np.uint64(us), np.uint64(them)))
        tested += 1
        if wp > 0:
            fired += 1
            if wp == 3:
                fired_d2 += 1
            else:
                fired_multi += 1
            if len(memo) > 200_000:
                memo.clear()
            ok, msg = check_position(us, them, ep, memo)
            if not ok:
                print(f"RANDOM FAIL #{trial}: us={us:#x} them={them:#x} ep={ep:#x}: {msg}")
                failures += 1
                if failures >= 10:
                    break

    print(f"Soundness check complete: tested={tested}, fired={fired} (d2={fired_d2}, multi={fired_multi}), failures={failures}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
