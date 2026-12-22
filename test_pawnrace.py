"""Tests for the Pawn Race rules engine and its stdin/stdout protocol."""

from __future__ import annotations

import contextlib
import io
import random
import select
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import pawnrace as pr

ENGINE = Path(__file__).with_name("pawnrace.py")
_RUNNER = """
import sys
import pawnrace as pr

def first_legal(us, them, ep):
    return pr.generate_moves(us, them, ep)[0]

pr.play_game(sys.argv[1], sys.stdin, sys.stdout, chooser=first_legal)
"""


def _first_legal(us: int, them: int, ep: int) -> pr.Move:
    return pr.generate_moves(us, them, ep)[0]


class _TrackingInput(io.StringIO):
    """StringIO that counts how many lines were read from it."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.lines_read = 0

    def readline(self, *args: object, **kwargs: object) -> str:
        self.lines_read += 1
        return super().readline(*args, **kwargs)


def _apply_sequence(
    us: int, them: int, ep: int, sequence: list[tuple[str, bool]]
) -> tuple[int, int, int]:
    for san, by_white in sequence:
        move = pr.parse_move(us, them, ep, san, by_white=by_white)
        if move is None:
            raise AssertionError(f"could not parse {san!r}")
        us, them, ep = pr.make_child(us, them, ep, move)
    return us, them, ep


def _readline(stream, timeout: float = 20.0) -> str:
    ready, _, _ = select.select([stream], [], [], timeout)
    if not ready:
        raise AssertionError("timed out waiting for engine output")
    return stream.readline()


def _spawn(colour: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _RUNNER, colour],
        cwd=str(ENGINE.parent),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def _finish(proc: subprocess.Popen[str]) -> None:
    if proc.stdin is not None and not proc.stdin.closed:
        proc.stdin.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    if proc.stdout is not None:
        proc.stdout.close()


class BitboardRulesTest(unittest.TestCase):
    def test_flip_maps_ranks_and_is_involution(self) -> None:
        self.assertEqual(pr.flip(1 << 0), 1 << 56)
        self.assertEqual(pr.flip(1 << 8), 1 << 48)
        board = 0x0123456789ABCDEF
        self.assertEqual(pr.flip(pr.flip(board)), board)

    def test_initial_gaps_remove_the_named_files(self) -> None:
        white, black, ep = pr.initial_position("a", "h")
        self.assertEqual(ep, 0)
        self.assertEqual(white.bit_count(), 7)
        self.assertEqual(black.bit_count(), 7)
        self.assertFalse(white & (1 << 8))  # a2 missing
        self.assertTrue(white & (1 << 15))  # h2 present
        self.assertTrue(black & (1 << 48))  # a7 present
        self.assertFalse(black & (1 << 55))  # h7 missing

        for bad_white, bad_black in (
            ("i", "a"),
            ("a", "i"),
            ("ab", "c"),
            ("", "a"),
            (3, "a"),
            ("a", None),
        ):
            with self.subTest(white=bad_white, black=bad_black):
                with self.assertRaises(ValueError):
                    pr.initial_position(bad_white, bad_black)

    def test_initial_move_generation_and_san_round_trip(self) -> None:
        us, them, ep = pr.initial_position("a", "a")
        moves = pr.generate_moves(us, them, ep)
        labels = {pr.format_move(move, by_white=True) for move in moves}
        self.assertEqual(
            labels,
            {f"{file}{rank}" for file in "bcdefgh" for rank in ("3", "4")},
        )
        for move in moves:
            san = pr.format_move(move, by_white=True)
            with self.subTest(san=san):
                self.assertEqual(
                    pr.parse_move(us, them, ep, san, by_white=True), move
                )

    def test_black_san_round_trip(self) -> None:
        us, them, ep = pr.initial_position("a", "a")
        white_move = pr.parse_move(us, them, ep, "e4", by_white=True)
        self.assertIsNotNone(white_move)
        if white_move is None:
            return
        us, them, ep = pr.make_child(us, them, ep, white_move)
        moves = pr.generate_moves(us, them, ep)
        self.assertIn("d5", {pr.format_move(m, by_white=False) for m in moves})
        for move in moves:
            san = pr.format_move(move, by_white=False)
            with self.subTest(san=san):
                self.assertEqual(
                    pr.parse_move(us, them, ep, san, by_white=False), move
                )
                self.assertIn(san[-1], "56")

    def test_double_push_cannot_jump_over_own_pawn(self) -> None:
        # a2 and a3 hold white pawns; a2 cannot double-push to a4.
        us = (1 << 8) | (1 << 16)
        them = 0
        moves = pr.generate_moves(us, them, 0)
        self.assertNotIn((1 << 8, 1 << 24, pr.DOUBLE), moves)
        quiet_destinations = {
            pr.format_move(move, by_white=True) for move in moves
        }
        self.assertIn("a4", quiet_destinations)  # a3-a4 single push remains
        self.assertNotIn("a5", quiet_destinations)

    def test_en_passant_capture_and_expiry(self) -> None:
        us, them, ep = pr.initial_position("a", "a")
        us, them, ep = _apply_sequence(
            us,
            them,
            ep,
            [("e4", True), ("e6", False), ("e5", True), ("d5", False)],
        )
        moves = pr.generate_moves(us, them, ep)
        ep_moves = [move for move in moves if move[2] == pr.EN_PASSANT]
        self.assertEqual(len(ep_moves), 1)
        self.assertEqual(pr.format_move(ep_moves[0], by_white=True), "exd6")
        us_after, them_after, ep_after = pr.make_child(
            us, them, ep, ep_moves[0]
        )
        self.assertEqual(us_after.bit_count(), 6)  # black lost the d-pawn
        self.assertEqual(them_after.bit_count(), 7)
        self.assertEqual(ep_after, 0)

        # A different move declines en passant, so the right disappears.
        other = pr.parse_move(us, them, ep, "b3", by_white=True)
        self.assertIsNotNone(other)
        if other is None:
            return
        _, _, ep_expired = pr.make_child(us, them, ep, other)
        self.assertEqual(ep_expired, 0)

    def test_black_en_passant_capture(self) -> None:
        us, them, ep = pr.initial_position("a", "a")
        us, them, ep = _apply_sequence(
            us,
            them,
            ep,
            [
                ("h3", True),
                ("e5", False),
                ("h4", True),
                ("e4", False),
                ("d4", True),
            ],
        )
        moves = pr.generate_moves(us, them, ep)
        ep_moves = [move for move in moves if move[2] == pr.EN_PASSANT]
        self.assertEqual(len(ep_moves), 1)
        self.assertEqual(pr.format_move(ep_moves[0], by_white=False), "exd3")
        us_after, them_after, ep_after = pr.make_child(
            us, them, ep, ep_moves[0]
        )
        self.assertEqual(us_after.bit_count(), 6)  # white lost the d-pawn
        self.assertEqual(them_after.bit_count(), 7)
        self.assertEqual(ep_after, 0)

    def test_normal_capture_is_not_en_passant(self) -> None:
        us, them, ep = pr.initial_position("a", "a")
        us, them, ep = _apply_sequence(
            us, them, ep, [("e4", True), ("d5", False)]
        )
        move = pr.parse_move(us, them, ep, "exd5", by_white=True)
        self.assertIsNotNone(move)
        if move is None:
            return
        self.assertEqual(move[2], pr.CAPTURE)
        us_after, them_after, _ = pr.make_child(us, them, ep, move)
        self.assertEqual(us_after.bit_count(), 6)
        self.assertEqual(them_after.bit_count(), 7)

    def test_parse_rejects_non_diagonal_captures(self) -> None:
        us = 1 << 8  # a2
        them = (1 << 18) | (1 << 19)  # c3 and d3
        self.assertIsNone(pr.parse_move(us, them, 0, "axc3", by_white=True))
        self.assertIsNone(pr.parse_move(us, them, 0, "axd3", by_white=True))
        self.assertIsNotNone(
            pr.parse_move(us, 1 << 17, 0, "axb3", by_white=True)
        )

    def test_reachable_state_move_parity(self) -> None:
        rng = random.Random(20261222)
        for white_gap in ("a", "d", "h"):
            for black_gap in ("a", "d", "h"):
                us, them, ep = pr.initial_position(white_gap, black_gap)
                turn_white = True
                for _ in range(80):
                    moves = pr.generate_moves(us, them, ep)
                    if not moves:
                        break
                    self.assertEqual(len(moves), len(set(moves)))
                    for move in moves:
                        san = pr.format_move(move, by_white=turn_white)
                        with self.subTest(
                            gaps=white_gap + black_gap,
                            turn_white=turn_white,
                            san=san,
                        ):
                            self.assertEqual(
                                pr.parse_move(
                                    us,
                                    them,
                                    ep,
                                    san,
                                    by_white=turn_white,
                                ),
                                move,
                            )
                    move = rng.choice(moves)
                    if move[1] & pr.RANK_8:
                        break
                    us, them, ep = pr.make_child(us, them, ep, move)
                    turn_white = not turn_white

    def test_promotion_generation_and_san(self) -> None:
        us = 1 << 48  # a7 in normalised coordinates
        them = 1 << 8
        moves = pr.generate_moves(us, them, 0)
        labels = {pr.format_move(move, by_white=True): move for move in moves}
        self.assertIn("a8", labels)
        self.assertEqual(labels["a8"][1], 1 << 56)
        self.assertEqual(pr.format_move(labels["a8"], by_white=False), "a1")

        blocked = 1 << 56  # enemy pawn sits on a8
        moves = pr.generate_moves(us, blocked, 0)
        labels = {pr.format_move(move, by_white=True) for move in moves}
        self.assertNotIn("a8", labels)

    def test_capture_promotion(self) -> None:
        us = 1 << 49  # b7
        them = 1 << 56  # a8
        moves = pr.generate_moves(us, them, 0)
        promotion = (1 << 49, 1 << 56, pr.CAPTURE)
        self.assertIn(promotion, moves)
        self.assertEqual(pr.format_move(promotion, by_white=True), "bxa8")
        self.assertEqual(pr.format_move(promotion, by_white=False), "bxa1")
        self.assertEqual(
            pr.parse_move(us, them, 0, "bxa8", by_white=True), promotion
        )

    def test_has_legal_move_matches_generate_moves_on_random_states(
        self,
    ) -> None:
        rng = random.Random(77)
        checked = 0
        for _ in range(60):
            state = pr.initial_position(
                rng.choice(pr.FILES), rng.choice(pr.FILES)
            )
            for _ in range(rng.randrange(1, 30)):
                moves = pr.generate_moves(*state)
                self.assertEqual(pr.has_legal_move(*state), bool(moves))
                checked += 1
                if not moves:
                    break
                state = pr.make_child(*state, rng.choice(moves))
        self.assertGreater(checked, 400)

    def test_no_legal_move(self) -> None:
        us = 1 << 8  # a2
        them = 1 << 16  # a3 blocks the pawn
        self.assertFalse(pr.has_legal_move(us, them, 0))
        self.assertEqual(pr.generate_moves(us, them, 0), [])
        self.assertFalse(pr.has_legal_move(0, them, 0))  # no pawns left
        self.assertTrue(pr.has_legal_move(1 << 8, 0, 0))


class PlayGameControlFlowTest(unittest.TestCase):
    def test_malformed_gaps_line_raises(self) -> None:
        for gaps_line in ("abc\n", "aaxxx\n", "ai\n", "\n"):
            with self.subTest(gaps_line=gaps_line):
                out = io.StringIO()
                with self.assertRaises(ValueError):
                    pr.play_game(
                        "W", io.StringIO(gaps_line), out, chooser=_first_legal
                    )
                self.assertEqual(out.getvalue(), "")

    def test_gap_chooser_is_used_for_black(self) -> None:
        calls: list[str] = []
        out = io.StringIO()

        class CheckingInput(io.StringIO):
            def readline(self, *args: object, **kwargs: object) -> str:
                calls.append(out.getvalue())
                return super().readline(*args, **kwargs)

        def gap_chooser() -> str:
            calls.append("chosen")
            return "hb"

        inp = CheckingInput("hb\n")
        pr.play_game(
            "B",
            inp,
            out,
            chooser=_first_legal,
            gap_chooser=gap_chooser,
        )
        # The gap pair is announced before stdin is read (otherwise a real
        # opponent waiting for our announcement would deadlock).
        self.assertEqual(calls[0], "chosen")
        self.assertGreaterEqual(len(calls), 2)
        self.assertTrue(all(value == "HB\n" for value in calls[1:]))
        self.assertEqual(out.getvalue(), "HB\n")

    def test_gap_chooser_is_ignored_for_white(self) -> None:
        def gap_chooser() -> str:
            raise AssertionError("gap chooser must not run for White")

        out = io.StringIO()
        pr.play_game(
            "W",
            io.StringIO("aa\n"),
            out,
            chooser=_first_legal,
            gap_chooser=gap_chooser,
        )
        self.assertIn(out.getvalue().strip(), {"b3", "b4"})

    def test_invalid_gap_chooser_result_raises(self) -> None:
        for choice in ("abc", "ai", "", 42):
            with self.subTest(choice=choice):
                out = io.StringIO()

                def gap_chooser(result: object = choice) -> str:
                    return result  # type: ignore[return-value]

                with self.assertRaises(ValueError):
                    pr.play_game(
                        "B",
                        io.StringIO("aa\n"),
                        out,
                        chooser=_first_legal,
                        gap_chooser=gap_chooser,
                    )
                self.assertEqual(out.getvalue(), "")

    def test_illegal_opponent_move_raises(self) -> None:
        out = io.StringIO()
        with self.assertRaises(ValueError):
            pr.play_game(
                "B", io.StringIO("aa\nz9\n"), out, chooser=_first_legal
            )
        self.assertEqual(out.getvalue(), "AA\n")

    def test_illegal_chooser_move_raises(self) -> None:
        out = io.StringIO()
        with self.assertRaises(ValueError):
            pr.play_game(
                "W",
                io.StringIO("aa\n"),
                out,
                chooser=lambda us, them, ep: (1, 1, pr.QUIET),
            )
        self.assertEqual(out.getvalue(), "")

    def test_default_chooser_is_an_unimplemented_hook(self) -> None:
        out = io.StringIO()
        with self.assertRaises(NotImplementedError):
            pr.play_game("W", io.StringIO("aa\n"), out)
        self.assertEqual(out.getvalue(), "")

    def test_replacing_module_choose_move_is_picked_up(self) -> None:
        out = io.StringIO()
        with mock.patch.object(pr, "choose_move", _first_legal):
            pr.play_game("W", io.StringIO("aa\n"), out)
        self.assertIn(out.getvalue().strip(), {"b3", "b4"})

    def test_no_legal_move_returns_without_moving(self) -> None:
        # Stalemated side to move: a2 blocked by a3.
        state = (1 << 8, 1 << 16, 0)
        inp = _TrackingInput("aa\n")
        out = io.StringIO()
        calls: list[tuple[int, int, int]] = []

        def chooser(us: int, them: int, ep: int) -> pr.Move:
            calls.append((us, them, ep))
            return _first_legal(us, them, ep)

        with mock.patch.object(pr, "initial_position", return_value=state):
            pr.play_game("W", inp, out, chooser=chooser)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(calls, [])
        self.assertEqual(inp.lines_read, 1)

    def test_capturing_last_pawn_draws_and_stops(self) -> None:
        # White a2 captures the only black pawn on b3; Black has no legal move.
        state = (1 << 8, 1 << 17, 0)
        capture = pr.parse_move(*state, "axb3", by_white=True)
        self.assertIsNotNone(capture)
        if capture is None:
            return
        inp = _TrackingInput("aa\n")
        out = io.StringIO()
        with mock.patch.object(pr, "initial_position", return_value=state):
            pr.play_game(
                "W", inp, out, chooser=lambda us, them, ep: capture
            )
        self.assertEqual(out.getvalue(), "axb3\n")
        self.assertEqual(inp.lines_read, 1)

    def test_blocking_move_stalemating_opponent_draws(self) -> None:
        # White pawns a2, b2; black pawn a3. b2-b3 leaves Black with no move.
        state = ((1 << 8) | (1 << 9), 1 << 16, 0)
        moves = pr.generate_moves(*state)
        blocking = [
            move
            for move in moves
            if pr.format_move(move, by_white=True) == "b3"
        ]
        self.assertEqual(len(blocking), 1)
        inp = _TrackingInput("aa\n")
        out = io.StringIO()
        with mock.patch.object(pr, "initial_position", return_value=state):
            pr.play_game(
                "W", inp, out, chooser=lambda us, them, ep: blocking[0]
            )
        self.assertEqual(out.getvalue(), "b3\n")
        self.assertEqual(inp.lines_read, 1)

    def test_opponent_promotion_returns(self) -> None:
        # Confirmed gaps "hb": White's b-pawn is unopposed and promotes.
        out = io.StringIO()
        inp = io.StringIO("hb\nb4\nb5\nb6\nb7\nb8\n")
        pr.play_game("B", inp, out, chooser=_first_legal)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "AA")
        self.assertEqual(len(lines), 5)  # gap + four Black replies

    def test_main_usage_and_error_handling(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(pr.main([]), 2)
        self.assertIn("usage:", stderr.getvalue())

        stderr = io.StringIO()
        with (
            mock.patch.object(sys, "stdin", io.StringIO("abc\n")),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(pr.main(["W"]), 1)
        self.assertIn("invalid gaps line", stderr.getvalue())

        stderr = io.StringIO()
        with (
            mock.patch.object(sys, "stdin", io.StringIO("aa\n")),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(pr.main(["W"]), 1)
        self.assertIn("no move chooser", stderr.getvalue())


class ProtocolTest(unittest.TestCase):
    def test_cli_usage_error(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ENGINE)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_cli_stub_error(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ENGINE), "W"],
            input="aa\n",
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("no move chooser", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_white_first_move(self) -> None:
        white = _spawn("W")
        self.addCleanup(_finish, white)
        if white.stdin is None or white.stdout is None:
            self.fail("subprocess pipes were not created")
        white.stdin.write("aa\n")
        white.stdin.flush()
        first = _readline(white.stdout).strip()
        us, them, ep = pr.initial_position("a", "a")
        move = pr.parse_move(us, them, ep, first, by_white=True)
        self.assertIsNotNone(move, first)
        if move is not None:
            self.assertIn(move, pr.generate_moves(us, them, ep))

    def test_black_announces_gaps_and_replies(self) -> None:
        black = _spawn("B")
        self.addCleanup(_finish, black)
        if black.stdin is None or black.stdout is None:
            self.fail("subprocess pipes were not created")
        gaps = _readline(black.stdout).strip()
        self.assertEqual(gaps, pr.DEFAULT_GAPS)
        black.stdin.write(gaps.lower() + "\n")
        black.stdin.write("b4\n")
        black.stdin.flush()
        reply = _readline(black.stdout).strip()
        us, them, ep = pr.initial_position(gaps[0], gaps[1])
        white_move = pr.parse_move(us, them, ep, "b4", by_white=True)
        self.assertIsNotNone(white_move)
        if white_move is None:
            return
        us, them, ep = pr.make_child(us, them, ep, white_move)
        move = pr.parse_move(us, them, ep, reply, by_white=False)
        self.assertIsNotNone(move, reply)
        if move is not None:
            self.assertIn(move, pr.generate_moves(us, them, ep))

    def test_two_engines_play_to_game_over(self) -> None:
        white = _spawn("W")
        self.addCleanup(_finish, white)
        black = _spawn("B")
        self.addCleanup(_finish, black)
        if (
            white.stdin is None
            or black.stdin is None
            or white.stdout is None
            or black.stdout is None
        ):
            self.fail("subprocess pipes were not created")

        gaps = _readline(black.stdout).strip()
        self.assertEqual(gaps, "AA")
        for proc in (white, black):
            proc.stdin.write(gaps.lower() + "\n")
            proc.stdin.flush()

        us, them, ep = pr.initial_position(gaps[0], gaps[1])
        turn_white = True
        game_over = False
        for _ in range(120):
            current = white if turn_white else black
            other = black if turn_white else white
            line = _readline(current.stdout, timeout=10.0)
            self.assertTrue(line, "engine exited before moving")
            san = line.strip()
            move = pr.parse_move(us, them, ep, san, by_white=turn_white)
            self.assertIsNotNone(move, san)
            if move is None:
                break
            self.assertIn(move, pr.generate_moves(us, them, ep))
            if move[1] & pr.RANK_8:
                game_over = True
                break
            us, them, ep = pr.make_child(us, them, ep, move)
            if us == 0 or not pr.has_legal_move(us, them, ep):
                game_over = True
                break
            other.stdin.write(san + "\n")
            other.stdin.flush()
            turn_white = not turn_white
        self.assertTrue(game_over, "self-play did not finish")


if __name__ == "__main__":
    unittest.main()
