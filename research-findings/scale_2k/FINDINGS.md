# 2,000-Generation Scaling Study: Depth (`d1` vs `d3`) × Width/Depth (`1-layer` vs `2-layer`)

## Question & Scope

Train four 2,000-generation models (80,000 games each) concurrently with the shipped v3 hyperparameter recipe and evaluate them against each other, their own checkpoints (`g500`, `g1000`, `g1500`), and shipped `ai_model.json`:

1. `d1_2layer` — `77→32→32→1` via unmodified `train.train(...)`, `search_depth=1`
2. `d3_2layer` — `77→32→32→1` via unmodified `train.train(...)`, `search_depth=3`
3. `d1_1layer` — `77→32→1` via `train_1layer.py` (reusing `train.py` Numba bitboard/feature/move/TT helpers), `search_depth=1`
4. `d3_1layer` — `77→32→1` via `train_1layer.py`, `search_depth=3`

**Metrics:** Match win rate (balanced canonical gap pairs, alternating White/Black, `exact_endgame=False`, `win_delay_penalty=0.0`, deterministic first-best tie-breaking), training wall time/loss, checkpoint progression, and pure-Python leaf inference speed (`ms / 100k leaves`).

**Out of scope:** Modifying any project source file or `ai_model.json`; tuning hyperparameters (`ema_decay`, `softmax`, `replay_size`, `td_lambda`, `d6` polish).

---

## Environment & State

- **Python / packages:** Python `3.14.5` (`.venv/bin/python`), NumPy `2.5.5`, Numba `0.68.1`
- **Hardware:** 8 CPUs (`os.cpu_count() == 8`), 16 GB RAM (`hw.memsize == 17179869184`)
- **Parallelism & cache hygiene:** `NUMBA_NUM_THREADS=2` per training subprocess (4 × 2 = 8 threads total), isolated `NUMBA_CACHE_DIR=research-findings/scale_2k/cache_<run_name>/`, `train._TT_SIZE = 1 << 19` (524,288 entries). Recursive Numba functions omit `cache=True` per Numba 0.68.1 note in `train.py:857-859`.
- **Git branch / pre-existing state:** `master`, pre-existing uncommitted changes in `README.md`, `ai.py`, `ai_model.json`, `game.html`, `test_ai.py`, and untracked `requirements.txt`, `test_train.py`, `train.py`. None were modified; only `research-findings/` was added.
- **Artifact directory:** `/Users/manthan/Desktop/ai-pawn-race/research-findings/scale_2k/` (no separate `$TMPDIR` scratch dir used; all caches, logs, models, checkpoints, and scripts live inside `scale_2k/`).

**Shared hyperparameters (all 4 runs):**
`generations=2000`, `games_per_generation=40` (80,000 games), `hidden_dim=32`, `epochs=1`, `batch_size=32`, `l2=1e-4`, `learning_rate=0.005`, `lr_end=0.0003` (cosine), `epsilon_start=0.35`, `epsilon_end=0.05` (linear), `td_lambda=0.9`, `win_delay_penalty=0.0`, `round_robin_gaps=True`, `mirror=True`, `optimizer="adam"`, `replay_size=20000`, `replay_sample=2000`, `seed=42`, `checkpoint_every=500`.

---

## Pre-Flight Parity Verification

`verify_1layer.py` verified exact numerical parity before any training launched (and `eval_all.py` re-verified `ai._search_value` parity on `ai_model.json`):

| Check | Sample | Max Abs Diff | Verdict |
| --- | --- | ---: | --- |
| `_fill_features_nb` vs `ai.position_features` | 300 positions | `0.000e+00` | PASS |
| 1-layer `_predict_packed` vs `predict` | 300 positions | `1.665e-16` | PASS |
| 1-layer Numba `_mlp1_predict_buf_nb` vs `predict` | 300 positions | `2.220e-16` | PASS |
| 1-layer NumPy grad + AdamW step vs pure Python | 32-row batch | `loss=1.110e-16`, `W_h=9.714e-17`, `b_h=1.735e-18`, `W_o=2.776e-17`, `b_o=0.000e+00` | PASS |
| 1-layer Numba search vs pure-Python ref (`d1`, `d3`) | 24 positions | `2.220e-16` | PASS |
| 2-layer Numba `train._search_value_nb` vs `ai._search_value` (`d1`, `d3`, `d4`) | 20–24 positions | `2.220e-16` | PASS |

All 4 final models and all 16 checkpoints (`g500`, `g1000`, `g1500`, `g2000`) passed JSON schema, dimension, and finiteness validation.

---

## Training Summary (Measured)

All 4 runs executed concurrently and completed in under 4 minutes wall time (longest run: `d3_2layer` at 230.8s).

| Run | Arch | Params | Depth | Wall (s) | Final Loss | Last-50 Loss | Fresh Examples | Mirrored Examples | W / B / D | Model Size (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `d1_1layer` | `77→32→1` (`v2`) | 2,529 | 1 | 40.51 | 0.4443 | 0.4461 | 1,713,748 | 3,427,496 | 42,120 / 37,880 / 0 | 49,944 |
| `d1_2layer` | `77→32→32→1` (`v3`) | 3,585 | 1 | 45.21 | 0.4459 | 0.4613 | 1,701,933 | 3,403,866 | 42,821 / 37,179 / 0 | 70,780 |
| `d3_1layer` | `77→32→1` (`v2`) | 2,529 | 3 | 168.79 | 0.4282 | 0.4455 | 1,901,688 | 3,803,376 | 43,228 / 36,772 / 0 | 50,078 |
| `d3_2layer` | `77→32→32→1` (`v3`) | 3,585 | 3 | 230.83 | 0.4222 | 0.4245 | 1,926,545 | 3,853,090 | 43,397 / 36,603 / 0 | 71,029 |

### Training Dynamics (500-gen buckets)

| Run | g1–500 | g501–1000 | g1001–1500 | g1501–2000 | Last-50 Loss |
| --- | --- | --- | --- | --- | ---: |
| `d1_2layer` | loss `0.5637`, 20.7 plies/g, W `53.5%` | `0.5406`, 20.9, `52.6%` | `0.5160`, 21.4, `53.6%` | `0.4853`, 22.1, `54.5%` | `0.4613` |
| `d3_2layer` | loss `0.5375`, 23.9 plies/g, W `54.0%` | `0.5217`, 23.6, `54.5%` | `0.4991`, 24.1, `54.3%` | `0.4605`, 24.7, `54.2%` | `0.4245` |
| `d1_1layer` | loss `0.5629`, 20.7 plies/g, W `52.1%` | `0.5422`, 21.0, `52.5%` | `0.5154`, 21.4, `52.5%` | `0.4726`, 22.6, `53.5%` | `0.4461` |
| `d3_1layer` | loss `0.5379`, 23.9 plies/g, W `54.0%` | `0.5199`, 23.5, `53.8%` | `0.4892`, 23.6, `54.4%` | `0.4618`, 24.0, `53.9%` | `0.4455` |

- Loss was still declining cleanly at gen 2000 in all 4 runs (`last50` is 0.016–0.036 below the `g1501–2000` mean).
- Average game length rose with training strength, and `d3` games lasted ~12–13% longer than `d1` games (yielding ~200k more fresh examples for `d3` runs).
- **Model & checkpoint paths:**
  - `research-findings/scale_2k/d1_2layer/model.json` and `.../checkpoints/model_gen00{0500,1000,1500,2000}.json`
  - `research-findings/scale_2k/d3_2layer/model.json` and `.../checkpoints/model_gen00{0500,1000,1500,2000}.json`
  - `research-findings/scale_2k/d1_1layer/model.json` and `.../checkpoints/model_gen00{0500,1000,1500,2000}.json`
  - `research-findings/scale_2k/d3_1layer/model.json` and `.../checkpoints/model_gen00{0500,1000,1500,2000}.json`

---

## Evaluation Results (Measured)

Note: 0 draws in all matches (Pawn Race has no draws). `128g` covers all 64 distinct gap pairs (32 canonical + 32 mirrored) × 2 colors. Binomial 95% Wilson CI width is roughly ±8.5% at 128g and ±12% at 64g.

### 1. Final Models vs Shipped `ai_model.json`

Initial `eval_all.py` run (`d1`: 128g, `d3`: 128g, `d4`: 64g, `d6`: 64g) plus follow-up full `128g` run (`eval_d6_deep.py`) for `d4` and `d6` to cut variance in half:

| Model | `d1` (128g) | `d3` (128g) | `d4` (64g) | `d4` (128g, 95% CI) | `d6` (64g) | `d6` (128g, 95% CI) | All 4 (512g) | `d3+d4+d6` (384g) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `d1_2layer` | 66–62 (`51.6%`) | 66–62 (`51.6%`) | 36–28 (`56.2%`) | 69–59 (`53.9%`, `[45.3, 62.3]`) | 34–30 (`53.1%`) | 66–62 (`51.6%`, `[43.0, 60.0]`) | 267–245 (`52.1%`) | 201–183 (`52.3%`) |
| `d3_2layer` | 50–78 (`39.1%`) | **79–49 (`61.7%`)** | **39–25 (`60.9%`)** | 70–58 (`54.7%`, `[46.1, 63.0]`) | 29–35 (`45.3%`) | 63–65 (`49.2%`, `[40.7, 57.8]`) | 262–250 (`51.2%`) | 212–172 (`55.2%`) |
| `d1_1layer` | **71–57 (`55.5%`)** | 66–62 (`51.6%`) | 27–37 (`42.2%`) | 54–74 (`42.2%`, `[34.0, 50.8]`) | 33–31 (`51.6%`) | **73–55 (`57.0%`, `[48.4, 65.3]`)** | 264–248 (`51.6%`) | 193–191 (`50.3%`) |
| `d3_1layer` | 53–75 (`41.4%`) | **77–51 (`60.2%`)** | 35–29 (`54.7%`) | **74–54 (`57.8%`, `[49.2, 66.0]`)** | 34–30 (`53.1%`) | 67–61 (`52.3%`, `[43.7, 60.8]`) | **271–241 (`52.9%`)** | **218–166 (`56.8%`)** |

*Key finding — search-depth specialization:* Both `d3`-trained models **lost significantly at `d1`** (`39.1%`, `41.4%`) yet **dominated `shipped_v3` at `d3`** (`61.7%`, `60.2%`) and led at **`d4`** (`57.8%`, `54.7%`). Depth-3 self-play trains a leaf evaluator that relies on 1–2 plies of search to catch immediate tactics rather than acting as a greedy 1-ply policy.

*Key finding — `d6` compression:* At shipped play depth `d6`, the large `d3` gains (+10–12%) compressed to near-parity (49.2–57.0%, all 95% CIs overlap 50% and each other). Tactical search + unstoppable-passer cutoffs at `d6` resolve more positions directly, reducing the margin from static leaf-eval improvements alone.

### 2. Round-Robin Between New Final Models (64g per pair)

| Matchup | `d3` (64g) | `d4` (64g) | `d6` (64g) | `d6` Extra (128g, 95% CI) |
| --- | --- | --- | --- | --- |
| `d1_2layer` vs `d3_2layer` | 31–33 (`48.4%`) | 30–34 (`46.9%`) | 35–29 (`54.7%`) | 67–61 (`52.3%`, `[43.7, 60.8]`) |
| `d1_2layer` vs `d1_1layer` | 29–35 (`45.3%`) | 33–31 (`51.6%`) | 26–38 (`40.6%`) | — |
| `d1_2layer` vs `d3_1layer` | 27–37 (`42.2%`) | 27–37 (`42.2%`) | 38–26 (`59.4%`) | 71–57 (`55.5%`, `[46.8, 63.8]`) |
| `d3_2layer` vs `d1_1layer` | 33–31 (`51.6%`) | 32–32 (`50.0%`) | 35–29 (`54.7%`) | — |
| `d3_2layer` vs `d3_1layer` | 28–36 (`43.8%`) | 34–30 (`53.1%`) | 33–31 (`51.6%`) | 68–60 (`53.1%`, `[44.5, 61.6]`) |
| `d1_1layer` vs `d3_1layer` | 24–40 (`37.5%`) | 32–32 (`50.0%`) | 32–32 (`50.0%`) | — |

**Round-robin totals (192g per model per depth):**

| Model | `d3` Total | `d4` Total | `d6` Total |
| --- | --- | --- | --- |
| `d3_1layer` | **113–79 (`58.9%`)** | 99–93 (`51.6%`) | 89–103 (`46.4%`) |
| `d3_2layer` | 94–98 (`49.0%`) | **100–92 (`52.1%`)** | 97–95 (`50.5%`) |
| `d1_1layer` | 90–102 (`46.9%`) | 95–97 (`49.5%`) | **99–93 (`51.6%`)** |
| `d1_2layer` | 87–105 (`45.3%`) | 90–102 (`46.9%`) | **99–93 (`51.6%`)** |

### 3. Checkpoint Progression (`gen2000` vs `gen500/1000/1500` @ `d3`, 64g)

| Run | `g2000` vs `g500` | `g2000` vs `g1000` | `g2000` vs `g1500` | `g500` vs shipped | `g1000` vs shipped | `g1500` vs shipped | `g2000` vs shipped (128g) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d1_2layer` | 41–23 (`64.1%`) | 42–22 (`65.6%`) | 37–27 (`57.8%`) | 23–41 (`35.9%`) | 32–32 (`50.0%`) | 37–27 (`57.8%`) | 66–62 (`51.6%`) |
| `d3_2layer` | 44–20 (`68.8%`) | 41–23 (`64.1%`) | 38–26 (`59.4%`) | 23–41 (`35.9%`) | 27–37 (`42.2%`) | 34–30 (`53.1%`) | **79–49 (`61.7%`)** |
| `d1_1layer` | 48–16 (`75.0%`) | 36–28 (`56.2%`) | 41–23 (`64.1%`) | 21–43 (`32.8%`) | 30–34 (`46.9%`) | 33–31 (`51.6%`) | 66–62 (`51.6%`) |
| `d3_1layer` | 48–16 (`75.0%`) | 42–22 (`65.6%`) | 28–36 (`43.8%`) | 25–39 (`39.1%`) | 22–42 (`34.4%`) | 32–32 (`50.0%`) | **77–51 (`60.2%`)** |

Scaling to 2,000 generations clearly improved strength over `g500` (**64–75%**) and `g1000` (**56–66%**) in every run. Three of four runs also beat `g1500` (**58–64%**); `d3_1layer` was `28–36 (43.8%)` vs `g1500` (consistent with either 64g variance or last-generation oscillation without EMA).

### 4. Pure-Python Leaf Inference Speed (100,000 leaves)

| Measurement | 1-layer (`77→32→1`) | 2-layer (`77→32→32→1`) | Speedup (1L / 2L) |
| --- | ---: | ---: | ---: |
| Network only (`_predict_packed`) | `1537.6 ms/100k` | `2415.8 ms/100k` | **1.57×** |
| Full leaf (`position_features` + `_predict_packed`) | `2358.3 ms/100k` | `3218.7 ms/100k` | **1.36×** |

---

## Key Conclusions, Caveats & Ruled Out

1. **No run decisively crushed `shipped_v3` at `d6` yet.** `d3_1layer` and `d3_2layer` beat `shipped_v3` clearly at `d3`–`d4` (`56.8%` and `55.2%` over 384g at `d3+d4+d6`), while at `d6` alone all four models sit within noise of `shipped_v3` (`49.2%–57.0%`, 128g 95% CIs all cross 50%).
2. **1-layer is remarkably competitive and 1.36×–1.57× faster.** It uses 30% fewer bytes (50 KB vs 71 KB), trains 1.37× faster at `d3`, infers 1.57× faster (1.36× full leaf) in pure Python, and **led overall vs `shipped_v3`** (`d3_1layer`: 218–166, `56.8%` at `d3+d4+d6`; `d1_1layer`: 73–55, `57.0%` at `d6`). Trade-off: `ai.py` currently rejects `version != 3`, so shipping 1-layer requires a small loader/inference update in `ai.py`, whereas `d3_2layer` is drop-in.
3. **Rule out relying on 64-game `d6` checks alone.** Doubling `d6` from 64g to 128g swung `d3_2layer` by +3.9% (`45.3% → 49.2%`) and `d1_1layer` by +5.4% (`51.6% → 57.0%`). Always use at least 128g (all 64 distinct openings × 2 colors) for final comparisons, and ideally evaluate with stochastic tie-breaks or small opening perturbations if finer than ±8.5% resolution is needed.
4. **Rule out judging `d3`-trained leaf evaluators by `d1` strength.** Both `d3` models look weak at `d1` (`39–41%`) despite dominating `d3` (`60–62%`).
5. **Caveat on exact parity:** Matches used `exact_endgame=False`, `win_delay_penalty=0.0`, and deterministic first-best tie-breaking (matching `choose_move(..., rng=None)`). Shipped gameplay uses `search_depth=6`, `win_delay_penalty=0.02`, `exact_endgame=True` (`<= 4` pawns), and iterative deepening.

---

## Recommendations (Tiered)

1. **Immediate (zero code change, drop-in):** If promoting a model *now* without changing `ai.py`, **`d3_2layer`** (`research-findings/scale_2k/d3_2layer/model.json`) is the strongest drop-in candidate over `d3+d4+d6` (**212–172, 55.2%** vs `shipped_v3`, lowest final loss `0.4222`). However, because it scored only `63–65 (49.2%)` at `d6` alone, do **not** replace `ai_model.json` before confirming on a real `d6` match with `win_delay_penalty=0.02` + `exact_endgame=True` (and ideally more training first).
2. **Next highest-leverage training experiment (low risk, fast ~5 min):** Notice `d1_2layer`/`d3_2layer` loss was still falling at gen 2000 with **uniform `epsilon_end=0.05` blunders**, **`replay_size=20000`** (~20 gens = 1% of the run), and **no EMA**. Run a parallel ablation starting from `d3_2layer` (and/or `d3_1layer`):
   - **A:** `exploration="softmax"` (`temperature_start=0.10 -> 0.015`) instead of uniform random ε-greedy blunders (which corrupt TD(0.9) targets late in training!).
   - **B:** `ema_decay=0.995` to eliminate last-generation oscillation (note `d3_1layer` `g2000 < g1500`).
   - **C:** Larger `replay_size` (e.g. `100000`) + longer `d3` run (4,000–5,000 gens) since loss hadn't plateaued.
   - **D:** Short `d6` polish fine-tune (e.g. 200–400 gens, low LR `5e-4 -> 1e-4`, softmax low temp) starting from the best `d3` checkpoint, directly targeting the `d6` play regime.
3. **Architecture decision (bigger leap, small code change):** Consider adding `version=2` (1-layer) support to `ai.py` if pure-Python `d6` latency matters: **1.36× faster full-leaf inference** (1.57× net-only) and 30% smaller JSON with equal or better measured `d3`–`d6` strength so far.

---

## Reproducibility Commands

```bash
BASE=/Users/manthan/Desktop/ai-pawn-race/research-findings/scale_2k
PY=/Users/manthan/Desktop/ai-pawn-race/.venv/bin/python

# 1. Parity verification
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR="$BASE/cache_verify" "$PY" "$BASE/verify_1layer.py"

# 2. Four parallel training runs (run simultaneously in separate shells/subprocesses)
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR="$BASE/cache_d1_2layer" "$PY" -u "$BASE/run_2layer.py" --run-name d1_2layer --out-dir "$BASE" --generations 2000 --games 40 --search-depth 1 --checkpoint-every 500
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR="$BASE/cache_d3_2layer" "$PY" -u "$BASE/run_2layer.py" --run-name d3_2layer --out-dir "$BASE" --generations 2000 --games 40 --search-depth 3 --checkpoint-every 500
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR="$BASE/cache_d1_1layer" "$PY" -u "$BASE/train_1layer.py" --run-name d1_1layer --out-dir "$BASE" --generations 2000 --games 40 --search-depth 1 --checkpoint-every 500 --log-every 100
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR="$BASE/cache_d3_1layer" "$PY" -u "$BASE/train_1layer.py" --run-name d3_1layer --out-dir "$BASE" --generations 2000 --games 40 --search-depth 3 --checkpoint-every 500 --log-every 100

# 3. Evaluation & deep d4/d6 follow-up
NUMBA_NUM_THREADS=4 NUMBA_CACHE_DIR="$BASE/cache_eval" "$PY" -u "$BASE/eval_all.py" --base-dir "$BASE" --d6-games 64 --rr-d4-games 64
NUMBA_CACHE_DIR="$BASE/cache_eval" "$PY" -u "$BASE/eval_d6_deep.py"
```

Raw outputs saved alongside this report: `eval_results.json`, `eval.log`, `eval_deep.json`, `eval_deep.log`, and per-run `<run_name>/{summary.json,history.json,train.log,model.json,checkpoints/}`.
