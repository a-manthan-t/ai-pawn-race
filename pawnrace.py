"""Pawn Race bitboard rules engine using the Kotlin variant's W/B protocol.

Run as ``python3 pawnrace.py W`` or ``python3 pawnrace.py B``.  Black first
prints its chosen gap pair (for example ``AA``), both sides read the confirmed
gap pair from stdin, and then White moves first.  Quiet moves are written as
``a4`` and captures as ``axb4`` (including en passant).

Internally a position is a tuple ``(us, them, ep)`` of 64-bit bitboards in a
normalised frame: ``us`` is always the side to move and always moves towards
rank 8; after every move the boards are flipped and swapped.  This is the same
normalisation idea as the Kotlin bitboard implementation.  First promotion
wins; a side to move with no legal moves (or no pawns) draws.

This module deliberately contains no move-selection algorithm.  ``play_game``
accepts a ``chooser`` callback for moves and, when playing Black, a
``gap_chooser`` callback for the starting gap pair; implement
``choose_move`` or pass your own callbacks.  Without ``gap_chooser`` Black
announces :data:`DEFAULT_GAPS`.  The move callback receives the normalised
state and returns one of the moves from :func:`generate_moves`.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from typing import TextIO

FULL = (1 << 64) - 1
EMPTY = 0

# Bit layout is little-endian rank/file: bit = file + 8 * rank_index.
FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080
NOT_FILE_A = FULL ^ FILE_A
NOT_FILE_H = FULL ^ FILE_H
RANK_2 = 0xFF00
RANK_7 = 0x00FF000000000000
RANK_8 = 0xFF << 56

FILES = "abcdefgh"
FILES_SET = frozenset(FILES)

QUIET = 0
CAPTURE = 1
DOUBLE = 2
EN_PASSANT = 4

DEFAULT_GAPS = "AA"

Move = tuple[int, int, int]
MoveChooser = Callable[[int, int, int], Move]
GapChooser = Callable[[], str]


def flip(board: int) -> int:
    """Flip a bitboard vertically, mapping rank r to rank 7 - r."""
    return int.from_bytes(board.to_bytes(8, "little"), "big")


def initial_position(white_gap: str, black_gap: str) -> tuple[int, int, int]:
    """Build the starting normalised position from the two gap files.

    Raises:
        ValueError: If either gap is not a letter from ``a`` to ``h``.
    """
    if not isinstance(white_gap, str) or not isinstance(black_gap, str):
        raise ValueError("gap files must be letters from 'a' to 'h'")
    white_gap = white_gap.lower()
    black_gap = black_gap.lower()
    if white_gap not in FILES_SET or black_gap not in FILES_SET:
        raise ValueError("gap files must be letters from 'a' to 'h'")
    white_file = FILES.index(white_gap)
    black_file = FILES.index(black_gap)
    white = RANK_2 & ~(1 << (8 + white_file))
    black = RANK_7 & ~(1 << (48 + black_file))
    return white, black, EMPTY


def _iter_bits(mask: int) -> Iterator[int]:
    """Yield each set bit of ``mask`` as a one-bit integer."""
    while mask:
        bit = mask & -mask
        mask ^= bit
        yield bit


def generate_moves(us: int, them: int, ep: int) -> list[tuple[int, int, int]]:
    """Generate all legal moves for the side to move (normalised frame).

    Promoting moves are included; check ``move[1] & RANK_8`` to detect one.
    """
    occupied = us | them
    empty = FULL ^ occupied
    moves: list[tuple[int, int, int]] = []

    for to in _iter_bits((us << 8) & empty):
        moves.append((to >> 8, to, QUIET))

    step = ((us & RANK_2) << 8) & empty
    for to in _iter_bits((step << 8) & empty):
        moves.append((to >> 16, to, DOUBLE))

    for to in _iter_bits(((us & NOT_FILE_A) << 7) & them):
        moves.append((to >> 7, to, CAPTURE))

    for to in _iter_bits(((us & NOT_FILE_H) << 9) & them):
        moves.append((to >> 9, to, CAPTURE))

    if ep:
        sources = (ep & NOT_FILE_H) >> 7
        if sources & us:
            moves.append((sources & -sources, ep, EN_PASSANT))
        sources = (ep & NOT_FILE_A) >> 9
        if sources & us:
            moves.append((sources & -sources, ep, EN_PASSANT))

    return moves


def has_legal_move(us: int, them: int, ep: int) -> bool:
    """Return whether the side to move has at least one legal move."""
    if not us:
        return False
    occupied = us | them
    empty = FULL ^ occupied
    if (us << 8) & empty:
        return True
    step = ((us & RANK_2) << 8) & empty
    if (step << 8) & empty:
        return True
    if ((us & NOT_FILE_A) << 7) & them:
        return True
    if ((us & NOT_FILE_H) << 9) & them:
        return True
    if ep:
        sources = ((ep & NOT_FILE_H) >> 7) | ((ep & NOT_FILE_A) >> 9)
        if sources & us:
            return True
    return False


def make_child(
    us: int, them: int, ep: int, move: tuple[int, int, int]
) -> tuple[int, int, int]:
    """Apply a move and return the flipped/swapped child state."""
    from_bit, to_bit, flags = move
    new_us = (us ^ from_bit) | to_bit
    if flags & CAPTURE:
        new_them = them ^ to_bit
    elif flags & EN_PASSANT:
        new_them = them ^ (to_bit >> 8)
    else:
        new_them = them
    new_ep = flip(to_bit >> 8) if flags & DOUBLE else EMPTY
    return flip(new_them), flip(new_us), new_ep


def _san_square(square: int, by_white: bool) -> tuple[str, int]:
    file, normalized_rank = square & 7, square >> 3
    actual_rank = normalized_rank + 1 if by_white else 8 - normalized_rank
    return FILES[file], actual_rank


def format_move(move: tuple[int, int, int], *, by_white: bool) -> str:
    """Format a normalised move using the protocol's SAN dialect.

    ``by_white`` selects whose perspective the move is written from: White's
    normalised frame runs up the board, Black's runs down it.
    """
    from_bit, to_bit, flags = move
    from_square = from_bit.bit_length() - 1
    to_square = to_bit.bit_length() - 1
    to_file, to_rank = _san_square(to_square, by_white)
    destination = f"{to_file}{to_rank}"
    if flags & (CAPTURE | EN_PASSANT):
        from_file = FILES[from_square & 7]
        return f"{from_file}x{destination}"
    return destination


def parse_move(
    us: int, them: int, ep: int, san: str, *, by_white: bool
) -> tuple[int, int, int] | None:
    """Parse a protocol SAN move for the side to move, or return ``None``.

    ``by_white`` tells whether the side to move is White so board ranks map to
    the normalised frame correctly; ``ep`` is the current en passant target
    bit.  Returns ``None`` for malformed SAN or any move not legal here.
    """
    san = san.strip().lower()
    if len(san) == 4 and san[1] == "x":
        from_file_char, to_file_char, to_rank_char = san[0], san[2], san[3]
        if (
            from_file_char not in FILES
            or to_file_char not in FILES
            or to_rank_char not in "12345678"
        ):
            return None
        from_file = FILES.index(from_file_char)
        to_file = FILES.index(to_file_char)
        if abs(from_file - to_file) != 1:
            return None
        actual_rank = int(to_rank_char) - 1
        actual_to = 1 << (actual_rank * 8 + to_file)
        to_bit = actual_to if by_white else flip(actual_to)
        normalized_rank = (to_bit.bit_length() - 1) >> 3
        if normalized_rank == 0:
            return None
        from_bit = 1 << ((normalized_rank - 1) * 8 + from_file)
        if not (us & from_bit):
            return None
        if them & to_bit:
            return from_bit, to_bit, CAPTURE
        if ep and to_bit == ep:
            return from_bit, to_bit, EN_PASSANT
        return None

    if len(san) == 2 and san[0] in FILES and san[1] in "12345678":
        file = FILES.index(san[0])
        actual_rank = int(san[1]) - 1
        actual_to = 1 << (actual_rank * 8 + file)
        to_bit = actual_to if by_white else flip(actual_to)
        if to_bit & (us | them):
            return None
        one_back = to_bit >> 8
        if one_back & us:
            return one_back, to_bit, QUIET
        two_back = to_bit >> 16
        if two_back & us & RANK_2 and not (one_back & (us | them)):
            return two_back, to_bit, DOUBLE
        return None

    return None


def choose_move(us: int, them: int, ep: int) -> Move:
    """Return a legal move for the side to move (AI model hook).

    Raises:
        NotImplementedError: Always, until the AI move chooser is implemented.
    """
    raise NotImplementedError(
        "no move chooser is configured yet; implement choose_move() "
        "or pass a chooser callback to play_game()"
    )


def play_game(
    colour: str,
    input_stream: TextIO,
    output_stream: TextIO,
    *,
    chooser: MoveChooser | None = None,
    gap_chooser: GapChooser | None = None,
) -> None:
    """Play one game over the protocol streams using ``chooser`` for our moves.

    ``chooser`` receives the normalised ``(us, them, ep)`` state and must
    return a legal move tuple.  If it is ``None``, the module-level
    :func:`choose_move` is looked up at call time, so either replacing that
    function or passing a callback works; the default stub raises
    ``NotImplementedError`` on our turn.  When playing Black, ``gap_chooser``
    is called with no arguments to choose the two gap files; it returns a
    two-letter string (White's gap first, then Black's).  Without it Black
    announces ``DEFAULT_GAPS``.  The game ends on first promotion or when a
    side to move has no legal moves (a draw).  EOF on ``input_stream`` ends
    the game without further output.

    Raises:
        ValueError: If ``colour``, the gaps line, or the gap chooser's result
            is invalid, the opponent sends an illegal move, or ``chooser``
            returns an illegal move.
    """
    if len(colour) != 1 or colour.upper() not in ("W", "B"):
        raise ValueError("colour must be 'W' or 'B'")
    if chooser is None:
        chooser = choose_move
    is_white = colour.upper() == "W"
    if not is_white:
        choice = DEFAULT_GAPS if gap_chooser is None else gap_chooser()
        if not isinstance(choice, str):
            raise ValueError(f"invalid gap choice: {choice!r}")
        chosen_gaps = choice.strip().lower()
        if len(chosen_gaps) != 2 or any(
            ch not in FILES_SET for ch in chosen_gaps
        ):
            raise ValueError(f"invalid gap choice: {choice!r}")
        print(chosen_gaps.upper(), file=output_stream, flush=True)

    gaps_line = input_stream.readline()
    if not gaps_line:
        return
    gaps = gaps_line.strip().lower()
    if len(gaps) != 2 or any(ch not in FILES_SET for ch in gaps):
        raise ValueError(f"invalid gaps line: {gaps_line!r}")
    us, them, ep = initial_position(gaps[0], gaps[1])

    our_turn = is_white
    while True:
        if our_turn:
            moves = generate_moves(us, them, ep)
            if not moves:
                return
            move = chooser(us, them, ep)
            if move not in moves:
                raise ValueError(f"chooser returned illegal move: {move!r}")
            print(
                format_move(move, by_white=is_white),
                file=output_stream,
                flush=True,
            )
            if move[1] & RANK_8:
                return
            us, them, ep = make_child(us, them, ep, move)
            if not has_legal_move(us, them, ep):
                return
            our_turn = False
        else:
            line = input_stream.readline()
            if not line:
                return
            san = line.strip().lower()
            move = parse_move(us, them, ep, san, by_white=not is_white)
            if move is None:
                raise ValueError(f"invalid move from opponent: {line!r}")
            if move[1] & RANK_8:
                return
            us, them, ep = make_child(us, them, ep, move)
            if not has_legal_move(us, them, ep):
                return
            our_turn = True


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: ``python3 pawnrace.py W|B``."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0].upper() not in ("W", "B"):
        print("usage: python3 pawnrace.py W|B", file=sys.stderr)
        return 2
    try:
        play_game(args[0], sys.stdin, sys.stdout)
    except (NotImplementedError, ValueError) as exc:
        print(f"pawnrace: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
