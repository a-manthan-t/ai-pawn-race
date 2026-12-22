# d3_1layer Ablations and Promotion of `c_replay_long`

> **Historical note:** this report began with the 77-feature v3/v2 models.
> The current shipped `ai_model.json` is now `c3_features_v4` (84-feature v4
> feature set, 54,532 bytes); the old 77-feature weights remain archived at
> `research-findings/ablations/c_replay_long/model.json`.

## Scope

Four ablations were fine-tuned from `research-findings/scale_2k/d3_1layer/model.json`
(2,000-generation, 77→32→1 version-2 model, depth-3 self-play):

- **A `a_softmax`**: softmax exploration 0.10→0.015, epsilon baseline settings, 1,000 gens, replay 20k.
- **B `b_ema`**: epsilon exploration 0.05, EMA decay 0.995, 1,000 gens, replay 20k.
- **C `c_replay_long`**: softmax 0.10→0.015, EMA 0.995, replay 100,000, 1,500 gens (longer d3 schedule).
- **D `d_d6_polish`**: depth-6 self-play polish, softmax 0.08→0.015, EMA 0.99, low LR 5e-4→1e-4, 50 gens.

All used 40 games/generation, AdamW, `win_delay_penalty=0.0`, cosine LR
0.001→0.0002 (D: 5e-4→1e-4), `NUMBA_NUM_THREADS=2`, round-robin gaps.

## Training Results

| Run | Wall (s) | Final Loss | Last-50 Loss | Fresh Examples |
| --- | ---: | ---: | ---: | ---: |
| `a_softmax` | 222.7 | 0.3389 | 0.3563 | 1,049,854 |
| `b_ema` | 145.6 | 0.4144 | 0.4158 | 979,249 |
| `c_replay_long` | 306.1 | 0.3571 | 0.3556 | 1,575,927 |
| `d_d6_polish` | 409.6 | 0.4292 | 0.4092 | 53,209 |

`c_replay_long` had the best strength/loss trade-off among the 77-feature
runs and was promoted at that stage (50,084 bytes, version 2, hidden width
32); it was later superseded by the 84-feature `c3_features_v4` model.

## Evaluation (Fixed Shipped-Settings Evaluator)

Evaluator: `eval_shipped.py`, search depth 6, `win_delay_penalty=0.02`,
`exact_endgame=True`, balanced 128-game matches (all 64 gap pairs × both
colours). Numba root move selection was parity-checked against
`ai.choose_move` on 60 random position/depth cases (0 mismatches) after
fixing a root reorder return bug found in review.

| Match | Result (A–B) | A Win % | 95% CI |
| --- | ---: | ---: | --- |
| `c_replay_long` vs `base_d3l1` | 74–54 | 57.8% | [49.2, 66.0] |
| `c_replay_long` vs `d3_2layer` (v3) | 73–55 | 57.0% | [48.4, 65.3] |
| `c_replay_long` vs `a_softmax` | 69–59 | 53.9% | [45.3, 62.3] |
| `c_replay_long` vs `b_ema` | 74–54 | 57.8% | [49.2, 66.0] |
| `c_replay_long` vs `d_d6_polish` | 73–55 | 57.0% | [48.4, 65.3] |
| `c2_replay_long` vs `c_replay_long` | 61–67 | 47.7% | [39.2, 56.3] |
| `c_g500` vs `c_final` | 59–69 | 46.1% | [37.7, 54.7] |
| `c_g1000` vs `c_final` | 60–68 | 46.9% | [38.4, 55.5] |

All comparisons above use the fixed evaluator. Earlier ad-hoc numbers
produced before that fix and before the old shipped model was replaced are
discarded. The retained closest prior v3 candidate, `d3_2layer`, is beaten
57.0% by the promoted model.

### Feature-v4 continuation (`c3_features_v4`)

Implemented the v4 84-feature set from `research-findings/features_v4/`
(repurposed duplicate slots 53/54/55 plus appended features 77–83) in
`ai.py` and `train.py`, then ran 1,500 generations with the c_replay_long
recipe from the previous 77→84 warm-start mapping (8 threads, seed 106):
wall 183.8 s, 60,000 games, 1,584,086 fresh examples, final loss 0.3460,
last-50 0.3436, 250-gen loss buckets `0.3886 → 0.3860 → 0.3799 → 0.3691 →
0.3574 → 0.3488`.

| Match | Result (A–B) | A Win % | 95% CI |
| --- | ---: | ---: | --- |
| `c3_features_v4` vs exact old 77-feature baseline | 74–54 | 57.8% | [49.2, 66.0] |
| `c3_features_v4` vs unfurled 84-init baseline | 74–54 | 57.8% | [49.2, 66.0] |

The exact old baseline was verified to match the old 77-feature model to
0.0 max prediction difference by folding its duplicate weights into indices
42/43/44. `c3_features_v4` was promoted to `ai_model.json`.

### Further continuation (`c4_features_v4`, 2,000 generations)

Continued from `c3_features_v4` for 2,000 generations with the same recipe
(8 threads, seed 107, checkpoint every 500): wall 194.6 s, 80,000 games,
2,113,041 fresh examples, final loss 0.3500, last-50 0.3562, 250-gen loss
buckets `0.3855 → 0.3821 → 0.3805 → 0.3750 → 0.3730 → 0.3594 → 0.3537 →
0.3515`. Head-to-head at shipped settings (128 games each, vs previous
`c3_features_v4`):

| Checkpoint | Result | Win % | 95% CI |
| --- | ---: | ---: | --- |
| `g500` | 64–64 | 50.0% | [41.5, 58.5] |
| `g1000` | 72–56 | 56.2% | [47.6, 64.5] |
| `g1500` | 75–53 | 58.6% | [49.9, 66.8] |
| `g2000` | **77–51** | **60.2%** | [51.5, 68.2] |

`c4_features_v4` generation 2000 was promoted to `ai_model.json` (54,346
bytes). Speed comparison on the same 10k-state benchmark: Numba feature
extraction 9.93→10.04 ms/100k (+1.1%), pure-Python feature extraction
865.6→1060.5 ms/100k (+22.5%), pure-Python full leaf 2657→2914 ms/100k
(+9.7%); Numba full leaf 20.7 ms/100k.

### Final continuation (`c5_features_v4`, 3,000 generations)

Continued from `c4_features_v4` for 3,000 generations with the same recipe
(8 threads, seed 108, checkpoints every 500): wall 258.0 s, 120,000 games,
3,175,716 fresh examples, final loss 0.3451, last-50 0.3432, 500-gen buckets
`0.3803 → 0.3769 → 0.3706 → 0.3644 → 0.3597 → 0.3504`. Balanced 128-game
d6 matches vs previous `c4_features_v4`: g500 61–67 (47.7%), g1000 56–72
(43.8%), g1500 68–60 (53.1%), g2000 67–61 (52.3%), g2500 70–58 (54.7%),
g3000 70–58 (54.7%, CI [46.1, 63.0]). Generation 3000 was promoted and
kept in `ai_model.json`; a 256-game confirmation using seeded 2-ply perturbed
openings (all gap pairs/colours balanced) scored **129–127 (50.4%, 95% CI
[44.3, 56.5])** vs `c4_features_v4` (inconclusive rather than a detected
regression, so the newer model remains shipped; `c4` is archived at
`research-findings/ablations/c5_features_v4/prev_model.json`).

### Search upgrades from solved-depth research

Also implemented the actionable findings from
`research-findings/solved_depth8/FINDINGS.md`: sound `remaining_play_bound`
iterative-deepening cap in pure-Python and Numba search, and a Numba-only
win-only exact W/L proof gate (20k-node budget, persistent per-game exact TT,
enabled from estimated ply 8 via `make_chooser(exact_gate=True)`). Ruled-out
items (self-play truncation, replay filtering, learned solvedness head,
distance solver, losing-position exact moves) were intentionally not applied.

### Additional continuation (`c2_replay_long`)

A further 1,500 generations with the same c_replay_long recipe (seed 105,
continuing from `c_replay_long`) trained in 101.3 s (60,000 games, 1,579,650
fresh examples) and reached final loss 0.3385 / last-50 loss 0.3468, with
quarterly loss means still decreasing. Head-to-head at shipped settings it
scored 61–67 (47.7%, CI [39.2, 56.3]) against `c_replay_long`, so it was not
promoted. `c_replay_long` remains the shipped model.

## Gameplay Changes

- `ai.py`: accepts model schema version 2 (one hidden layer) and version 3;
  persistent per-game TT/hints/leaf memo in `make_chooser` with bounded
  quarter-eviction; cooperative cancellation and per-move time limits
  (default 3s, iterative deepening returns last completed depth); background
  pondering on the opponent's turn with cleanup before each own move;
  `ai.py play` enables pondering and accepts `--time-limit`/`--no-ponder`.
- `run.py`: timed two-process protocol referee with 5s default timeout,
  background queue line reader, move validation, and clean process teardown.
- `game.html`: regenerated 28-ply self-play demo from the promoted model.
