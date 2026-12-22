"""Tests for the timed protocol referee in ``run.py``."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import run

_FIRST_LEGAL = (
    "import sys\n"
    "import pawnrace as pr\n"
    "def choose(us, them, ep):\n"
    "    return pr.generate_moves(us, them, ep)[0]\n"
    "pr.play_game(sys.argv[1], sys.stdin, sys.stdout, chooser=choose)\n"
)
_SLEEPER = "import time; time.sleep(30)\n"
_PARTIAL = (
    "import sys, time; sys.stdout.write('AA'); "
    "sys.stdout.flush(); time.sleep(30)\n"
)
_ILLEGAL = (
    "import sys, time; sys.stdin.readline(); "
    "print('z9', flush=True); time.sleep(30)\n"
)
# The 27-ply DA game: after cxb5 Black has no legal moves, so it is a draw.
_DRAW_MOVES = [
    "g4", "d5", "a4", "c5", "f4", "g6", "a5", "g5", "fxg5",
    "d4", "b3", "e6", "h4", "e5", "h5", "e4", "h6", "e3",
    "g6", "fxg6", "g5", "c4", "bxc4", "d3", "cxd3", "b5", "cxb5",
]
_DRAW_SCRIPT = (
    "import sys\n"
    "import pawnrace as pr\n"
    f"MOVES = {_DRAW_MOVES!r}\n"
    "colour = sys.argv[1]\n"
    "mine = list(MOVES[0::2] if colour == 'W' else MOVES[1::2])\n"
    "def choose(us, them, ep):\n"
    "    return pr.parse_move(us, them, ep, mine.pop(0), by_white=(colour == 'W'))\n"
    "pr.play_game(colour, sys.stdin, sys.stdout, chooser=choose,\n"
    "             gap_chooser=lambda: 'DA')\n"
)


def _cmd(colour: str, code: str = _FIRST_LEGAL) -> list[str]:
    return [sys.executable, "-c", code, colour]


class RunRefereeTest(unittest.TestCase):
    def test_referee_completes_fast_game(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            winner = run.play_match(
                _cmd("W"), _cmd("B"), timeout=2.0, quiet=True
            )
        self.assertEqual(winner, 2)
        self.assertEqual(out.getvalue(), "")

    def test_referee_reports_no_legal_move_draw(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            winner = run.play_match(
                _cmd("W", _DRAW_SCRIPT),
                _cmd("B", _DRAW_SCRIPT),
                timeout=2.0,
            )
        self.assertEqual(winner, 0)
        self.assertIn("result Draw in 27 plies;", out.getvalue())
        with mock.patch.object(run, "play_match", return_value=0):
            self.assertEqual(run.main(["--quiet"]), 0)

    def test_referee_times_out_black_gap_choice(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            winner = run.play_match(
                _cmd("W"), _cmd("B", _SLEEPER), timeout=0.2, quiet=True
            )
        self.assertEqual(winner, -1)
        self.assertIn("no response", err.getvalue())

    def test_referee_rejects_illegal_move_and_premature_exit(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            winner = run.play_match(
                _cmd("W", _ILLEGAL), _cmd("B"), timeout=2.0, quiet=True
            )
        self.assertEqual(winner, -1)
        self.assertIn("illegal move", err.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            winner = run.play_match(
                _cmd("W"),
                _cmd("B", "import sys; sys.exit(2)\n"),
                timeout=2.0,
                quiet=True,
            )
        self.assertEqual(winner, -1)
        self.assertIn("exited", err.getvalue())

    def test_referee_times_out_partial_line(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            winner = run.play_match(
                _cmd("W"),
                _cmd("B", _PARTIAL),
                timeout=0.2,
                quiet=True,
            )
        self.assertEqual(winner, -1)
        self.assertIn("no response", err.getvalue())

    def test_main_reports_malformed_command(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = run.main(
                [
                    "--white-command",
                    "'",
                    "--black-command",
                    "true",
                    "--timeout",
                    "1",
                    "--quiet",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("run:", err.getvalue())

    def test_startup_timeout_applies_to_gap_and_first_white_move(self) -> None:
        slow_gap = (
            "import sys, time\n"
            "import pawnrace as pr\n"
            "time.sleep(0.4)\n"
            "def choose(us, them, ep):\n"
            "    return pr.generate_moves(us, them, ep)[0]\n"
            "pr.play_game('B', sys.stdin, sys.stdout, chooser=choose)\n"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            winner = run.play_match(
                _cmd("W"),
                _cmd("B", slow_gap),
                timeout=0.3,
                startup_timeout=1.0,
                quiet=True,
            )
        self.assertIn(winner, (1, 2))
        slow_white = (
            "import sys, time\n"
            "import pawnrace as pr\n"
            "def choose(us, them, ep):\n"
            "    if choose.first:\n"
            "        choose.first = False\n"
            "        time.sleep(0.4)\n"
            "    return pr.generate_moves(us, them, ep)[0]\n"
            "choose.first = True\n"
            "pr.play_game('W', sys.stdin, sys.stdout, chooser=choose)\n"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            winner = run.play_match(
                _cmd("W", slow_white),
                _cmd("B"),
                timeout=0.3,
                startup_timeout=1.0,
                quiet=True,
            )
        self.assertIn(winner, (1, 2))

    def test_main_rejects_bad_startup_timeout(self) -> None:
        for value in ("nan", "inf", "0", "-1"):
            with self.subTest(value=value):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code = run.main(
                        ["--startup-timeout", value, "--quiet"]
                    )
                self.assertEqual(code, 2)

    def test_main_rejects_non_finite_timeout(self) -> None:
        for value in ("nan", "inf", "0", "-1"):
            with self.subTest(value=value):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code = run.main(["--timeout", value])
                self.assertEqual(code, 2)

    def test_command_uses_model_and_play_budget(self) -> None:
        cmd = run._command_for("W", None, None, 5.0)
        self.assertIn("play", cmd)
        self.assertIn("W", cmd)
        self.assertIn("3.000", cmd)
        resolved = run._command_for("B", "relative.json", None, 3.0)
        model_arg = resolved[resolved.index("--model") + 1]
        self.assertEqual(model_arg, str(Path("relative.json").resolve()))
        self.assertTrue(run.REPO_ROOT.is_dir())


if __name__ == "__main__":
    unittest.main()
