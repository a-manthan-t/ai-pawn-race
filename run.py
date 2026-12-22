"""Referee two Pawn Race AI processes with per-move timeouts.

By default this launches ``ai.py play W`` and ``ai.py play B`` with the
shipped model, mediates the initial gap line, validates every move against
``pawnrace.py``, and enforces a response timeout (five seconds by default)
on gap announcements and moves.

Usage::

    python3 run.py
    python3 run.py --white-model a.json --black-model b.json --timeout 5
"""

from __future__ import annotations

import argparse
import math
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pawnrace as pr

REPO_ROOT = Path(__file__).resolve().parent


class _LineReader:
    """Background line reader with per-line timeout support."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._queue: queue.Queue[object] = queue.Queue()
        stream = proc.stdout

        def pump() -> None:
            try:
                if stream is not None:
                    for line in iter(stream.readline, ""):
                        self._queue.put(line)
            except Exception as exc:  # pragma: no cover - pipe teardown
                self._queue.put(exc)
            finally:
                self._queue.put(None)

        threading.Thread(target=pump, daemon=True).start()

    def readline(self, timeout: float, label: str) -> str:
        """Read one line within ``timeout`` seconds or raise."""
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"{label}: no response within {timeout:.2f}s"
            ) from exc
        if item is None:
            raise RuntimeError(f"{label}: engine exited before replying")
        if isinstance(item, BaseException):
            raise RuntimeError(f"{label}: read failed: {item}") from item
        return str(item)


def _write(proc: subprocess.Popen[str], line: str) -> None:
    if proc.stdin is None:
        raise RuntimeError("stdin pipe was not created")
    proc.stdin.write(line + "\n")
    proc.stdin.flush()


def _command_for(
    colour: str,
    model: str | None,
    command: str | None,
    time_limit: float,
) -> list[str]:
    if command is not None:
        return shlex.split(command)
    model_path = (
        Path(model).resolve()
        if model is not None
        else REPO_ROOT / "ai_model.json"
    )
    return [
        sys.executable,
        str(REPO_ROOT / "ai.py"),
        "play",
        colour,
        "--model",
        str(model_path),
        "--time-limit",
        f"{max(0.1, min(3.0, time_limit - 1.0)):.3f}",
    ]


def _stop_process(proc: subprocess.Popen[str]) -> str:
    stderr = ""
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass
    if proc.stderr is not None:
        try:
            stderr = proc.stderr.read()
        except OSError:
            stderr = ""
        try:
            proc.stderr.close()
        except OSError:
            pass
    return stderr


def play_match(
    white_cmd: list[str],
    black_cmd: list[str],
    timeout: float,
    *,
    max_plies: int = 200,
    quiet: bool = False,
    startup_timeout: float | None = None,
) -> int:
    """Run one protocol match with per-line ``timeout`` enforcement.

    Returns ``1`` if White wins, ``2`` if Black wins, ``0`` for a draw (no
    legal move for the side to move), or ``-1`` on a timeout, illegal move,
    premature exit, or match-limit error.  ``max_plies`` caps the game length,
    ``quiet`` suppresses per-move progress output, and ``startup_timeout``
    optionally allows extra time for Black's initial gap announcement and
    White's first reply (e.g. cold Numba compilation); it defaults to
    ``timeout``.
    """
    white: subprocess.Popen[str] | None = None
    black: subprocess.Popen[str] | None = None
    move_times: dict[str, list[float]] = {"W": [], "B": []}
    moves_played = 0
    winner = 0
    try:
        white = subprocess.Popen(
            white_cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        black = subprocess.Popen(
            black_cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        white_lines = _LineReader(white)
        black_lines = _LineReader(black)
        t0 = time.monotonic()
        gaps_line = black_lines.readline(
            timeout if startup_timeout is None else startup_timeout,
            "Black gap choice",
        ).strip()
        gap_elapsed = time.monotonic() - t0
        gaps = gaps_line.lower()
        if len(gaps) != 2 or any(ch not in pr.FILES_SET for ch in gaps):
            raise ValueError(f"invalid gap line from Black: {gaps_line!r}")
        if not quiet:
            print(
                f"gaps {gaps.upper()} (black {gap_elapsed:.3f}s)",
                flush=True,
            )
        for proc in (white, black):
            _write(proc, gaps)
        state = pr.initial_position(gaps[0], gaps[1])
        turn_white = True
        game_over = False
        while moves_played < max_plies:
            side = "W" if turn_white else "B"
            current = white if turn_white else black
            other = black if turn_white else white
            reader = white_lines if turn_white else black_lines
            moves = pr.generate_moves(*state)
            if not moves:
                winner = 0
                game_over = True
                break
            start = time.monotonic()
            move_timeout = timeout
            if (
                moves_played == 0
                and turn_white
                and startup_timeout is not None
            ):
                move_timeout = startup_timeout
            line = reader.readline(
                move_timeout,
                f"{'White' if turn_white else 'Black'} move",
            ).strip()
            elapsed = time.monotonic() - start
            move_times[side].append(elapsed)
            san = line.lower()
            move = pr.parse_move(*state, san, by_white=turn_white)
            if move is None:
                raise ValueError(
                    f"illegal move from "
                    f"{'White' if turn_white else 'Black'}: {line!r}"
                )
            if move not in moves:
                raise ValueError(
                    f"generated move from "
                    f"{'White' if turn_white else 'Black'} is not legal: "
                    f"{line!r}"
                )
            moves_played += 1
            if not quiet:
                print(
                    f"{moves_played:3d}. {'W' if turn_white else 'B'} "
                    f"{san:5s} {elapsed:6.3f}s",
                    flush=True,
                )
            if move[1] & pr.RANK_8:
                winner = 1 if turn_white else 2
                game_over = True
                break
            state = pr.make_child(*state, move)
            if not pr.has_legal_move(*state):
                winner = 0
                game_over = True
                break
            _write(other, san)
            turn_white = not turn_white
        if not game_over:
            raise RuntimeError(f"game exceeded {max_plies} plies")
    except (TimeoutError, RuntimeError, ValueError, OSError) as exc:
        print(f"run: {exc}", file=sys.stderr)
        return -1
    finally:
        white_err = _stop_process(white) if white is not None else ""
        black_err = _stop_process(black) if black is not None else ""
        if white_err.strip():
            print(f"white stderr:\n{white_err}", file=sys.stderr)
        if black_err.strip():
            print(f"black stderr:\n{black_err}", file=sys.stderr)
    label = {1: "White", 2: "Black"}.get(winner, "Draw")
    if not quiet:
        summary = []
        for side in ("W", "B"):
            times = move_times[side]
            if times:
                summary.append(
                    f"{side}: n={len(times)} max={max(times):.3f}s "
                    f"avg={sum(times) / len(times):.3f}s"
                )
        result = f"result {label}" + ("" if winner == 0 else " wins")
        print(
            f"{result} in {moves_played} plies; " + "; ".join(summary),
            flush=True,
        )
    return winner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a timed Pawn Race match between two AI processes"
    )
    parser.add_argument("--white-model", default=None)
    parser.add_argument("--black-model", default=None)
    parser.add_argument("--white-command", default=None)
    parser.add_argument("--black-command", default=None)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=None,
        help="optional timeout for Black gap and White first move (cold startups)",
    )
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for the timed match referee."""
    args = _build_parser().parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        print("run: timeout must be a finite positive number", file=sys.stderr)
        return 2
    if args.max_plies <= 0:
        print("run: max-plies must be positive", file=sys.stderr)
        return 2
    if args.startup_timeout is not None and (
        not math.isfinite(args.startup_timeout)
        or args.startup_timeout <= 0.0
    ):
        print(
            "run: startup-timeout must be a finite positive number",
            file=sys.stderr,
        )
        return 2
    startup_timeout = args.startup_timeout
    if startup_timeout is None:
        startup_timeout = max(args.timeout, 10.0)
    try:
        white_cmd = _command_for(
            "W", args.white_model, args.white_command, args.timeout
        )
        black_cmd = _command_for(
            "B", args.black_model, args.black_command, args.timeout
        )
        winner = play_match(
            white_cmd,
            black_cmd,
            args.timeout,
            max_plies=args.max_plies,
            quiet=args.quiet,
            startup_timeout=startup_timeout,
        )
    except (OSError, ValueError) as exc:
        print(f"run: {exc}", file=sys.stderr)
        return 2
    return 0 if winner in (0, 1, 2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
