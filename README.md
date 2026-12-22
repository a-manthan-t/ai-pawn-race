# Pawn Race (Python bitboard rules engine)

A Python port of the bitboard Pawn Race rules and stdin/stdout protocol from
the Kotlin reference. `pawnrace.py` is the rules and protocol layer; move
selection lives in `ai.py` as a self-play value network.

## Rules

- Pawns only, 7 per side; Black chooses one missing pawn file for each side.
- White moves first.
- Normal pawn moves, double pushes from the starting rank, diagonal captures,
  en passant, and first promotion wins.
- No legal move (or losing all pawns) is a loss for the side to move.

## Protocol

```bash
python3 pawnrace.py W   # engine plays White
python3 pawnrace.py B   # engine plays Black
```

- If playing Black, the engine prints its gap choice (White's gap first, then
  Black's). `pawnrace.py` on its own is rules-only and uses the placeholder
  `AA`; `ai.py play B` evaluates all 64 gap combinations and announces its
  best choice.
- Both sides read the confirmed gap line from stdin.
- White moves first. Quiet moves are written as `a4`; captures as `axb4`
  (including en passant). The engine prints each of its moves on its own line.
- `pawnrace.py` has no built-in move chooser; use `ai.py play W|B` to play
  with the AI. Calling `pawnrace.py` directly exits with a message on its turn.

## Engine hooks

`play_game` accepts keyword-only callbacks:

```python
def choose_move(us: int, them: int, ep: int) -> tuple[int, int, int]:
    ...

def gap_chooser() -> str:  # only called when playing Black
    ...
```

The state is `(us, them, ep)`: normalised 64-bit bitboards where `us` is the
side to move moving towards rank 8, and `ep` is the en passant target bit.
Return a move from `generate_moves(us, them, ep)` as
`(from_bit, to_bit, flags)`. `gap_chooser` returns two letters: White's
missing file followed by Black's. `ai.make_gap_chooser(model)` adapts
`ai.choose_gaps(model) -> (white_gap, black_gap)` to this hook. Without
`gap_chooser`, Black announces `DEFAULT_GAPS` (`AA`). The module's default
`choose_move` raises `NotImplementedError`.

## AI (`ai.py`)

`ai.py` implements a tiny AlphaZero-style value network with no third-party
dependencies. It encodes a normalised position as 77 features: eight per-file
blocks (pawn presence and furthest progress for both sides), aggregates for
material, progress, passed pawns, promotion threats and en passant, tactical
terms such as capturable, hanging, blocked, advanceable and promotion-ready
pawns, available en passant captures, and race distance, plus v3 race and
structure terms (clear-file promotion distance, passed-pawn distance,
race-winner flag, defended/double-push/mobility counts, stacked and isolated
files). The
features feed a 32-unit tanh hidden layer whose sigmoid output is the
probability (0 to 1) that the side to move wins. To choose a move it runs an
iterative-deepening negamax alpha-beta search with principal-variation search
and a transposition table (6 plies by default at play time, with the network
as the leaf evaluator, inline capture/promotion-first move generation, and
canonical en passant handling); terminal wins score 1.0. Values are
discounted by `1 - win_delay_penalty` per ply (default `0.02`) so faster wins
score higher than slower ones. `search_depth=1` reduces this to evaluating
every legal successor position and picking the one giving the mover the
highest win probability. When playing Black it also
chooses the starting position: it scores all 64 White-gap/Black-gap
combinations from Black's perspective (`1 - P(White wins)`) and announces the
best one. Gameplay gap selection (`make_gap_chooser`, `DEFAULT_GAP_SEARCH_DEPTH
= 2`) uses 2-ply search; `choose_gaps` defaults to the faster 1-ply network
evaluation for training.

Training is self-play reinforcement learning: the same network plays both
sides of games against itself (including Black's start-position choice) with
epsilon-greedy exploration (epsilon annealed from 0.35 to 0.10) and records
every visited position. Positions are labelled with lambda-returns
(`td_lambda` defaults to `0.9`, blending network bootstraps with the final
outcome; `1.0` is Monte Carlo and `0.0` is one-step TD) discounted by
`1 - win_delay_penalty` per ply (`--win-delay-penalty`, default `0.02`). The
resulting examples (plus left-right mirrors) go into a 20,000-position replay
buffer;
each generation samples 2,000 positions from it and updates the network with
AdamW (decoupled weight decay) to fit those targets using binary
cross-entropy loss. Training always uses fast 1-ply move selection (the
default of `self_play_game`); deeper search is available by calling
`self_play_game(..., search_depth=...)` directly, or during gameplay through
`choose_move`/`make_chooser`. The CLI exposes `--td-lambda`; periodic
checkpoints can be written with `--checkpoint-dir` and `--checkpoint-every`.
The shipped `ai_model.json` is a generation-700 checkpoint from an
800-generation, 40-games-per-generation v3 run (77 features) with
TD(λ)=0.9, AdamW, and `win_delay_penalty=0.02`; it beat the previous
60-feature model 77–51 at 1-ply and 79–49 at depth 4 across all 128 fixed
openings.

```bash
# Quick run (default; ~25 seconds here)
python3 ai.py train --generations 20 --games 30 --model ai_model.json
# Longer run (~10-13 minutes here, 32,000 games with current defaults)
python3 ai.py train --generations 800 --games 40 --seed 123 \
    --checkpoint-dir checkpoints --checkpoint-every 100 --model ai_model.json
python3 ai.py play W --model ai_model.json
python3 ai.py play B --model ai_model.json
```

Training shows an in-place progress bar (in a terminal) with the generation
count, loss, epsilon, elapsed time, and estimated time remaining; when stdout
is redirected it prints one log line per generation instead. It writes a
compact JSON model file (`ai_model.json` is about 50 KB, well under 1 MB). To
plug the model into `pawnrace.play_game` directly:

```python
import sys

import ai
import pawnrace as pr

model = ai.ValueNetwork.load("ai_model.json")
pr.play_game(
    "B",
    sys.stdin,
    sys.stdout,
    chooser=ai.make_chooser(model),
    gap_chooser=ai.make_gap_chooser(model),
)
```

## Demo

Open `game.html` for a browser replay of a 25-ply self-play game from the
shipped v3 checkpoint using the optimized 6-ply search, 2-ply gap choice, and
the win-delay penalty. Black chose gaps `BE` (White missing `b`, Black
missing `e`), and White won by promoting on `d8` on move 13.

## Tests

```bash
python3 -m unittest -v
```
