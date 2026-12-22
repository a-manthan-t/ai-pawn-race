# Pawn Race (Python bitboard rules engine)

A Python port of the bitboard Pawn Race rules and stdin/stdout protocol from
the Kotlin reference. `pawnrace.py` is the rules and protocol layer; move
selection and gameplay search live in `ai.py`, and self-play training lives
in `train.py`. Requires Python 3.12 or newer (tested on Python 3.14).

## Rules

- Pawns only, 7 per side; Black chooses one missing pawn file for each side.
- White moves first.
- Normal pawn moves, double pushes from the starting rank, diagonal captures,
  en passant, and first promotion wins.
- No legal move (including losing all pawns) is a draw.

## Protocol

```bash
python3 pawnrace.py W   # engine plays White
python3 pawnrace.py B   # engine plays Black
```

- If playing Black, the engine prints its gap choice (White's gap first, then
  Black's). `pawnrace.py` on its own is rules-only and uses the placeholder
  `AA`; `ai.py play B` evaluates the 32 canonical mirror-averaged gap pairs
  and announces its best choice.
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
missing file followed by Black's. `ai.make_gap_chooser(model)` returns a
gap chooser using the 32-pair mirror-averaged fast evaluation (`choose_gaps`
still exposes the full 64-pair API for training and explicit calls). Without
`gap_chooser`, Black announces `DEFAULT_GAPS` (`AA`). The module's default
`choose_move` raises `NotImplementedError`.

## AI (`ai.py`)

Core gameplay in `ai.py` has no required third-party dependencies. When
NumPy + Numba from `requirements.txt` are installed in a virtual environment,
play-time search uses the built-in Numba-accelerated implementation in
`ai.py` (a cached, cancellable iterative search with persistent per-game
tables, enabled by default); without them it falls back to the pure-Python
search. Self-play training in `train.py` uses the same optional NumPy +
Numba stack with a pure-Python fallback.

`ai.py` implements compact AlphaZero-style value networks with no third-party
dependencies. The shipped `version=4` model (`HybridSCReLUNetwork`,
`180→256→1` with SCReLU activation) combines 96 binary pawn-square inputs
(ranks 2–7 for both sides) with the 84 handcrafted v4 features: eight per-file
blocks (pawn presence and furthest progress for both sides), aggregates for
material, progress, passed pawns, promotion threats and en passant, tactical
terms such as capturable, hanging, blocked, advanceable and promotion-ready
pawns, available en passant captures, and race distance, plus v3 race and
structure terms (clear-file and passed-pawn race distances, race-winner flag,
defended/double-push/mobility counts, stacked and isolated files) and v4
terms (own/opponent unstoppable-passer flags, best attacked-pawn progress,
second-most-advanced pawns, opponent two-away count, clear-file race win
flag, clean passed pawns, opponent immobile pawns). Model `version=3` feeds
the 84 v4 features through two 32-unit tanh hidden layers (84→32→32→1);
`version=2` supports a single 32-unit tanh hidden layer (84→32→1). All output
the probability (0 to 1) that the side to move wins.

To choose a move, `ai.py` runs iterative-deepening alpha-beta search with
principal-variation search (PVS), aspiration windows (`delta=0.06` from depth
3), a 2-tier depth-independent transposition table (`1<<19` slots:
depth-preferred + always-replace with `stored_depth >= depth`), a separate
`1<<20`-entry leaf cache, a history heuristic with gravity/malus, and (for
`version=4` models) a 2-perspective incremental NNUE accumulator. Play-time
search has no artificial depth cap: iterative deepening runs until the
per-move time limit expires or the sound `remaining_play_bound` (sum of pawn
distances to promotion) is reached. With the Numba backend, from about ply 5
(`EXACT_GATE_MIN_PLY = 5`) the `make_chooser` exact gate attempts a bounded
(`500,000`-node, time-capped at `min(0.25s, 0.20 * time_limit)`) exact W/L/D
proof using a cached iterative solver with a lean dual-kind DF-PN fallback; on
a proven win it plays the winning move, and on a proven draw it swaps away if
the search move would hand the opponent a proven win. Search uses canonical
en passant handling, immediate-win detection, and a draw-rule-sound multi-ply
unstoppable-passer proof; terminal wins score 1.0 and no-legal-move draws
score 0.5. Values are discounted by `1 - win_delay_penalty` per ply (default
`0.02`) so faster wins score higher than slower ones. `search_depth=1`
reduces this to evaluating every legal successor position and picking the one
giving the mover the highest win probability. When playing Black it also
chooses the starting position from Black's perspective (`1 - P(White wins)`):
`choose_gaps` evaluates all 64 White-gap/Black-gap combinations (with 1-ply
network evaluation by default, used for training), while gameplay gap
selection (`make_gap_chooser` and `_GameChooser.choose_gaps`,
`DEFAULT_GAP_SEARCH_DEPTH = 7`) uses Numba-accelerated iterative deepening
sharing the game's transposition table, mirror averaging over the 32
canonical gap pairs, and `32@d4 → 12@d5 → 6@d6 → 3@target` successive
halving.

`make_chooser` keeps one transposition table, move-hint table and leaf memo
across every move of a game (bounded at 250,000 dict entries each in pure
Python, or fixed-size Numba arrays in `ai.py`) so each search starts
warm instead of rebuilding from scratch. It also bounds every own-turn search
with a per-move time limit (default 3 seconds; iterative deepening returns the
best move from the last completed depth, so a move is always produced
promptly) and ponders in a background thread on the opponent's turn using the
same shared tables (enabled by default; pass `ponder=False` to `make_chooser`
or `--no-ponder` to the CLI to disable it). Pondering has no depth cap and is
cleaned up before each own move and cooperatively cancelled through a
`threading.Event`. The `ai.py play` CLI also accepts `--time-limit SECONDS`
and `--no-numba`:

```bash
python3 ai.py play W --model ai_model.json --time-limit 3
python3 ai.py play B --model ai_model.json --time-limit 3 --no-ponder
python3 ai.py play W --model ai_model.json --no-numba
```

`run.py` is a small referee for two engine processes: it mediates the gap
line, validates moves, and enforces a response timeout (5 seconds by
default). The first cold Numba run compiles and caches both the search and
iterative exact/DF-PN kernels in the background; subsequent warm starts load
the cached search kernels in ~0.1s and the cached exact/DF-PN kernels in
~0.01s.
While a cold compile is in flight, the first move falls back to pure Python
within the normal 3s budget and pondering waits so compilation is not
starved. `run.py` allows a longer startup timeout for Black's gap line and
White's first reply (`--startup-timeout`, default at least 10s); a process
that exits very early during a cold compile may not persist the full kernel
cache for the next run:

```bash
python3 run.py                                  # shipped model plays itself
python3 run.py --white-model a.json --black-model b.json --timeout 5
```

## Training (`train.py`)

Training is self-play reinforcement learning: the same network plays both
sides of games against itself (including Black's start-position choice) with
epsilon-greedy exploration (epsilon annealed from 0.35 to 0.10 by default) and
records every visited position. Positions are labelled with untruncated
lambda-returns (`td_lambda` defaults to `0.9`, blending network bootstraps
from later positions with the final outcome; `1.0` is Monte Carlo and `0.0`
is one-step TD) discounted by `1 - win_delay_penalty` per ply
(`--win-delay-penalty`, default `0.02`). The resulting examples (plus
left-right mirrors) go into a 20,000-position replay buffer; each generation
samples 2,000 positions from it and updates the network with AdamW (decoupled
weight decay) to fit those targets using binary cross-entropy loss. Training
uses 1-ply alpha-beta self-play move selection by default
(`--search-depth`, default `1`); `--max-plies` caps each self-play game
(default `200`). With NumPy and Numba installed, `train.py` runs self-play
through a compiled Numba kernel (parallel across games with a fixed-size
transposition table) and vectorized NumPy batch fits; without them it falls
back to the pure-Python implementation.
Optional training upgrades include cosine learning-rate annealing with
`--lr-end`, round-robin gap scheduling with `--round-robin-gaps`, and
parallel self-play worker processes with `--workers`. Worker processes use
the spawn start method on macOS, so they require running from a script file
(not stdin/REPL) and do not inherit in-process monkeypatches; use `workers=1`
for patched/in-process runs. The training CLI in `train.py` (the training
entry point moved here from `ai.py train`) also exposes `--td-lambda`,
`--epsilon-start`/`--epsilon-end`, and periodic checkpoints via
`--checkpoint-dir` and `--checkpoint-every`.
The shipped `ai_model.json` is a `version=4` hybrid NNUE+v4 SCReLU network
(`180→256→1`, about 474 KB) trained from scratch under the no-legal-move=draw
rule for **10,000 generations equivalent (400,000 games: `290,816` depth-3 +
`109,184` depth-4)** with `research-findings/round2/tier4_train/`. Training
used exact horizontal mirror augmentation, a rolling replay buffer (~2.14M
positions), `3×` loss weighting on plies 0–8, blended outcome+search targets
on plies 0–10, decoupled AdamW (`wd=1e-3`), cosine learning-rate schedules,
and EMA (`0.999`). In balanced matches against the archived `c5` `version=2`
model (`research-findings/ablations/c5_features_v4/model.json`) it scored
**97–1–30 (76.2%)** at `d6` canonical, **177–7–72 (70.5%)** at `d6`
perturbed (256g), **173–3–80 (68.2%)** at `d7` perturbed (256g),
**99–0–29 (77.3%)** at `d8` canonical, and **351–13–148 (69.8%)** pooled
across 512 perturbed `d8` games. In live `0.10s/move` matches (both sides
using the upgraded search engine) it scored **37–3–24 (60.2%)** with
`exact_gate=True` and **42–0–22 (65.6%)** with `exact_gate=False`. Model
files accept schema `version=4` (`180`-input hybrid SCReLU), `version=3`
(`84`-input two hidden layers), and `version=2` (`84`-input one hidden
layer); other versions or widths are rejected on load.

(Historical note: the previous shipped `c5_features_v4` `version=2` model
remains archived at `research-findings/ablations/c5_features_v4/model.json`;
its original trainer `research-findings/scale_2k/train_1layer.py` predates
the no-legal-move=draw rule and is kept for historical reproducibility only.)

```bash
# Optional training venv (required for NumPy/Numba acceleration)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick run (default depth 1; ~1.2 seconds in the venv)
python3 train.py --generations 20 --games 30 --model ai_model.json
# Longer run (~31 seconds in the venv at depth 1; depth 3 is ~3 minutes)
python3 train.py --generations 800 --games 40 --seed 123 \
    --learning-rate 0.005 --lr-end 0.0003 --epsilon-end 0.05 \
    --win-delay-penalty 0.0 --round-robin-gaps \
    --checkpoint-dir checkpoints --checkpoint-every 100 --model ai_model.json
python3 ai.py play W --model ai_model.json
python3 ai.py play B --model ai_model.json
```

Training shows an in-place progress bar (in a terminal) with the generation
count, loss, epsilon, elapsed time, and estimated time remaining; when stdout
is redirected it prints one log line per generation instead. It writes a
compact JSON model file (`ai_model.json` is about 54 KB, well under 1 MB).
Note that `train.py --model PATH` is an **output** path and trains a fresh
two-hidden-layer (version 3) network; the shipped one-hidden-layer
(version 2, 84-feature) model is trained/continued with the Numba 1-layer
trainer in `research-findings/scale_2k/train_1layer.py`. To plug the model
into `pawnrace.play_game` directly:

```python
import sys

import ai
import pawnrace as pr

model = ai.ValueNetwork.load("ai_model.json")
with ai.make_chooser(model) as chooser:  # 3s limit + background pondering
    pr.play_game(
        "B",
        sys.stdin,
        sys.stdout,
        chooser=chooser,
        gap_chooser=ai.make_gap_chooser(model),
    )
```

## Demo

Open `game.html` for a browser replay of a 30-ply self-play game from the
shipped `version=4` `180→256→1` hybrid NNUE+v4 SCReLU model using
Numba-accelerated search (3s/move, 2-tier TT, PVS, history, incremental
accumulator, ply-5 exact W/L/D + DF-PN gate), 7-ply gap choice, and the
win-delay penalty. Black chose gaps `AG` (White missing `a`, Black missing
`g`), and Black won by promoting on `e1` on ply 30.

## Tests

```bash
python3 -m unittest -v
```
