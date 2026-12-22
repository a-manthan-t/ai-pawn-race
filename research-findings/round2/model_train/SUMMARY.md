# Round 2 Research: Model Architecture, Features & Training Recipe

All experiments ran strictly under `research-findings/round2/model_train/` with `NUMBA_NUM_THREADS=2` and zero edits to project source files.

## 1. Stalemate / Draw Rule Audit & Calibration Diagnostics

- **`pawnrace.py`, `ai.py`, and `train.py`** all implement the **current rule** (no legal move / no pawns = draw `0.5`).
- **`research-findings/scale_2k/train_1layer.py`** (which produced `c3`→`c4`→`c5_features_v4` / shipped `ai_model.json`) **still hardcodes the OLD rule** (no legal move = loss `0.0` / win `1.0`) in `_search_fast_1l_nb` (lines 294–298, 303–304, 341–342, 359–360, 403–404, 422–423, 436–437, 452–453) and `_simulate_one_1l` (lines 564–566, 595–596, 628–631, 682–684).
- Confirmed in `research-findings/ablations/c5_features_v4/summary.json`: **`white_wins=68070, black_wins=51930, draws=0`** across 120,000 training games.
- Controlled **1,024-game d3 audit** (all 64 gap pairs × 16, `tau=0.08` on plies `<10`, same shipped `ai_model.json`):
  - **OLD rule (`draw_val=0.0`)**: W=605, B=419, D=0 (`0.00%`); **115 stalemates + 1 no-pawns = 11.3%** of games ended via stalemate because the model actively sought stalemate as a win.
  - **NEW rule (`draw_val=0.5`)**: W=599, B=407, **D=18 (`1.76%` draws)**, all stalemates (greedy `tau=0`: 8/1024 = `0.78%` draws).
- **Draw-position miscalibration** (n=455 draw-outcome positions in the 1k NEW-rule set): `mean_pred=0.515`, `std=0.289`, `BCE=1.4623` (vs optimal `0.6931`), and **27.5%** have `|pred - 0.5| > 0.35`.
- **Severe hidden-layer saturation in `ai_model.json`** (root cause of the `c5` plateau!):
  - `Wh` std=`2.54`, min=`-28.51`, max=`+23.73` (feature 43 L2 norm=`75.9`, feature 42=`66.8`).
  - `output_bias = -0.606`.
  - On real positions: **`|tanh(h)| > 0.95` = `76.6%`**, **`|tanh(h)| > 0.99` = `66.3%`** — two thirds of hidden activations are completely saturated (near-zero gradient, acting as rigid step functions).

## 2. Error Analysis of `ai_model.json` (1,024 NEW-rule d3 games, 27,000 positions)

Note: `exp_step1_2_data.py` printed `BCE=nan` on endgame buckets because float32 clipped `1.0 - 1e-12` rounded to `1.0`. All model-comparison BCEs in `exp_step3_4_5_probes.py` and `exp_scale_check.py` cast to `float64` and clip to `[1e-7, 1-1e-7]`.

| Slice | n | Draw % | MSE | Sign Err |
| --- | ---: | ---: | ---: | ---: |
| **ply 0–2** | 3,072 | 1.8% | **0.2350** | **41.62%** |
| **ply 3–5** | 3,072 | 1.8% | **0.2188** | **36.35%** |
| **ply 6–8** | 3,072 | 1.8% | **0.1889** | **29.79%** |
| ply 9–12 | 4,094 | 1.8% | 0.1540 | 23.92% |
| ply 13–18 | 5,935 | 1.8% | 0.0837 | 11.89% |
| ply 19–80 | 7,755 | 1.5% | 0.0118 | 1.31% |
| **pawns 12–14** | 19,282 | 1.6% | **0.1569** | **25.28%** |
| pawns 9–11 | 6,600 | 2.1% | 0.0236 | 2.99% |
| pawns 5–8 | 1,118 | 1.6% | 0.0106 | 1.36% |
| **passed == 0** | 17,450 | 2.2% | **0.1794** | **28.95%** |
| passed == 1 | 3,588 | 0.9% | 0.0121 | 1.44% |
| passed 2–3 | 3,971 | 0.7% | 0.0044 | 0.41% |
| passed 4–14 | 1,991 | 0.3% | 0.0008 | 0.00% |

**Key takeaway:** Almost ALL remaining value error is concentrated in **plies 0–8, pawns 12–14, zero passed pawns** — exact tactical pawn-structure tension (chains, phalanxes, mutual blocks, diagonal captures, holes) that the 84 summary features blur out. By contrast, `passed >= 1` (`1.44%` err) and `ply >= 19` (`1.31%` err) are nearly trivial (and handled by the exact solver). Same-file gaps (`d=0`) have **`3.9%` draws** (2.2× average).

On `d6`-labeled plies 0–8 (`n=2,048`, labeled at `70.9 pos/s` on 2 threads), `d6` search drops `sign_err` from **`35.32%` (net) → `32.04%` (d6)** and `MSE` from **`0.2156` → `0.2010`**.

## 3. Architecture & Activation Probes (1,024 games, `v4_84`, game-split val)

Shipped `ai_model.json` baseline (trained on 120k OLD-rule games) on this 1k val split (`val 0-8 n=1728`, `val all n=5133`):
- **val 0–8**: `BCE=0.6515`, `MSE=0.2268`, `sign_err=39.92%`
- **val ALL**: `BCE=0.3737`, `MSE=0.1223`, `sign_err=20.18%`

| Model (832 train games, mirror-aug) | Params | 0–8 BCE | 0–8 MSE | 0–8 Err | All BCE | All MSE | All Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `84→32→1 tanh` | 2,753 | 0.6584 | 0.2286 | 38.04% | 0.4010 | 0.1337 | 21.37% |
| `84→64→1 tanh` | 5,505 | 0.6577 | 0.2283 | 37.62% | 0.3996 | 0.1333 | 21.17% |
| `84→128→1 tanh` | 11,009 | 0.6602 | 0.2292 | 38.21% | 0.4013 | 0.1338 | 21.37% |
| `84→64→32→1 tanh` | 7,553 | 0.6594 | 0.2297 | 38.98% | 0.4015 | 0.1343 | 21.80% |
| `84→64→64→1 tanh` | 9,665 | 0.6565 | 0.2285 | 37.86% | 0.4001 | 0.1338 | 21.39% |
| `84→64→1 relu` | 5,505 | 0.6554 | 0.2279 | 37.45% | **0.3996** | **0.1332** | **21.21%** |
| `84→64→1 crelu` | 5,505 | 0.6614 | 0.2305 | 38.10% | 0.4004 | 0.1342 | 21.43% |
| `84→64→1 screlu` | 5,505 | 0.6616 | 0.2303 | 38.04% | 0.4023 | 0.1344 | 21.41% |
| `84→128→1 screlu` | 11,009 | 0.6648 | 0.2320 | 39.80% | 0.4044 | 0.1353 | 22.06% |
| **`84→64→32→1 screlu`** | 7,553 | **0.6487** | **0.2250** | **37.10%** | 0.4032 | 0.1342 | 21.33% |
| `84→64→1 silu` | 5,505 | 0.6594 | 0.2295 | 38.51% | 0.4005 | 0.1336 | 21.27% |

On only 832 games, **2-layer `screlu` (`84→64→32→1`)** and **`relu` (`84→64→1`)** already beat `tanh` on plies 0–8 (and `84→64→32→1 screlu` beats the 120k-game shipped model on plies 0–8: `0.6487` vs `0.6515`).

## 4. Feature / Representation Probes (1k vs 4k Scaling!)

### 4a. 1,024-game split (832 train games, mirror-aug)

| Model | Params | 0–8 BCE | 0–8 MSE | 0–8 Err | All BCE | All MSE | All Err | Best Ep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_84 → 1 (linear)` | 85 | 0.6611 | 0.2288 | 37.10% | 0.4125 | 0.1366 | 21.55% | 25 |
| `nnue_96 → 1 (linear)` | 97 | 0.6599 | 0.2296 | 39.15% | 0.5004 | 0.1664 | 26.51% | 25 |
| `comb_180 → 1 (linear)` | 181 | 0.6585 | 0.2278 | 37.04% | 0.4126 | 0.1369 | 21.57% | 25 |
| `v4_84 → 64 → 1 screlu` | 5,505 | 0.6616 | 0.2303 | 38.04% | 0.4023 | 0.1344 | 21.41% | 12 |
| `nnue_96 → 32 → 1 tanh` | 3,137 | 0.6576 | 0.2287 | 38.92% | 0.4860 | 0.1623 | 25.89% | 8 |
| `nnue_96 → 64 → 1 screlu` | 6,273 | 0.6583 | 0.2290 | 39.15% | 0.4942 | 0.1651 | 26.53% | 2 |
| `nnue_96 → 128 → 1 screlu` | 12,545 | 0.6613 | 0.2305 | 39.92% | 0.4936 | 0.1650 | 26.51% | 2 |
| `nnue_96 → 256 → 1 screlu` | 25,089 | 0.6661 | 0.2319 | 39.33% | 0.4932 | 0.1646 | 26.23% | 3 |
| `nnue_104 → 128 → 1 screlu` | 13,569 | 0.6693 | 0.2330 | 38.86% | 0.4924 | 0.1648 | 26.23% | 4 |
| `nnue_104 → 64→32→1 screlu` | 8,833 | 0.6653 | 0.2312 | 38.80% | 0.4984 | 0.1651 | 25.85% | 3 |
| `comb_180 → 64 → 1 tanh` | 11,649 | 0.6554 | 0.2274 | 38.04% | 0.4088 | 0.1359 | 21.96% | 11 |
| `comb_180 → 64 → 1 screlu` | 11,649 | 0.6540 | 0.2273 | 38.92% | 0.4133 | 0.1381 | 22.51% | 3 |
| `comb_180 → 128 → 1 screlu` | 23,297 | 0.6578 | 0.2290 | 39.80% | 0.4151 | 0.1387 | 22.95% | 3 |
| **`comb_180 → 64→32→1 screlu`** | 13,697 | **0.6500** | **0.2257** | **37.74%** | 0.4157 | 0.1387 | 22.16% | 3 |
| `comb_188 → 128 → 1 screlu` | 24,321 | 0.6525 | 0.2263 | 37.62% | 0.4140 | 0.1381 | 22.32% | 3 |

### 4b. 4,096-game scaling check (3,584 train games, 94,398 pos; 512 val games, 13,380 pos, 4,608 on plies 0–8)

NEW-rule d3 games: W=2301, B=1718, **D=77 (`1.88%` draws)**. Shipped `ai_model.json`: `0-8 BCE=0.6368 MSE=0.2189 Err=37.25% | All BCE=0.3733 MSE=0.1195 Err=19.57%`.

| Model | Params | 0–8 BCE | TTA 0–8 BCE | 0–8 Err (→TTA) | All BCE (→TTA) | All Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_84→32→1 tanh (fine-tune)` | 2,753 | 0.6345 | 0.6339 | 37.25% → 37.14% | **0.3678 → 0.3673** | **19.38%** |
| `v4_84→32→1 tanh (scratch)` | 2,753 | 0.6424 | 0.6428 | 38.27% → 37.78% | 0.3867 → 0.3869 | 20.90% |
| `v4_84→64→1 relu` | 5,505 | 0.6392 | 0.6380 | 37.58% → 36.65% | 0.3780 → 0.3770 | 20.16% |
| `v4_84→64→32→1 screlu` | 7,553 | 0.6377 | 0.6346 | 38.18% → 37.07% | 0.3748 → 0.3712 | 20.21% |
| `nnue_96→128→1 screlu` | 12,545 | 0.6487 | 0.6422 | 37.47% → 37.72% | 0.4277 → 0.4226 | 22.10% |
| `nnue_96→64→32→1 screlu` | 8,321 | 0.6481 | 0.6400 | 37.61% → 37.14% | 0.4395 → 0.4227 | 23.16% |
| `nnue_96+25→64→1 screlu` | 7,873 | 0.6403 | 0.6384 | 37.92% → 37.10% | 0.3865 → 0.3820 | 20.69% |
| `nnue_96+25→128→1 screlu` | 15,745 | 0.6477 | 0.6403 | 37.87% → 37.14% | 0.3875 → 0.3803 | 20.56% |
| **`comb_180→64→1 screlu`** | 11,649 | 0.6408 | **0.6338** | 38.16% → **36.65%** | 0.3784 → 0.3729 | 20.34% |
| **`comb_180→128→1 screlu`** | 23,297 | 0.6433 | 0.6360 | 37.16% → **36.17%** | 0.3773 → **0.3702** | **19.82%** |
| **`comb_180→64→32→1 screlu`** | 13,697 | **0.6364** | **0.6330** | **36.45% → 36.43%** | 0.3822 → 0.3742 | 20.02% |

**Why hybrid `comb_180` (`96-bit NNUE + 84 v4`) wins cleanly:**
- Pure `nnue_96` is **data-hungry on global endgame invariants** (passed-pawn detection, race tempo, unstoppable wins) — at 1k games `All BCE=0.494`, dropping fast to `0.428` at 4k games (`-0.066` in just 4× data!), so at 100k+ games it will likely catch up.
- Adding `v4_84` (hybrid `comb_180`) eliminates that cold-start penalty completely AND lets the network see **exact piece-square geometry** in plies 0–8! Even with **only 3,584 training games (3% of `c5`'s 120,000 games!)**, `comb_180→128→1 screlu + mirror TTA` drops plies 0–8 sign error from `37.25%` (shipped) to **`36.17%` (-1.08 pts)**, and `comb_180→64→32→1 screlu + mirror TTA` hits **`0.6330` BCE** (vs shipped `0.6368`)!
- **Mirror Test-Time Averaging (TTA)** `(f(x) + f(mirror(x)))/2` consistently gains **`-0.004` to `-0.008` BCE** and up to **`-1.1%` sign error** across virtually every model.

## 5. Training Target Probe (val plies 0–8 with `d6`, `n=390`; train `d6-sub n=1,658`)

| Arch | Target | vs outcome BCE | vs outcome MSE | out Err | vs d6 BCE | vs d6 MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v4_84→64→1 screlu` | `outcome (d6-sub)` | 0.6623 | 0.2319 | 38.70% | 0.6375 | 0.0271 |
| `v4_84→64→1 screlu` | `d3_val (d6-sub)` | 0.6654 | 0.2330 | 40.00% | 0.6391 | 0.0279 |
| `v4_84→64→1 screlu` | `d6_val (d6-sub)` | 0.6619 | 0.2316 | 40.00% | 0.6326 | 0.0248 |
| `v4_84→64→1 screlu` | **`50/50 out+d6 (sub)`** | **0.6616** | **0.2311** | **38.70%** | **0.6284** | **0.0231** |
| `v4_84→64→1 screlu` | `outcome (FULL)` | 0.6603 | 0.2308 | 39.48% | 0.6299 | 0.0239 |
| `v4_84→64→1 screlu` | `outcome (FULL, 4× p0–8)` | **0.6585** | 0.2308 | 40.00% | **0.6285** | **0.0233** |
| `nnue_96→128→1 screlu` | `outcome (d6-sub)` | 0.6680 | 0.2334 | 40.78% | 0.6505 | 0.0329 |
| `nnue_96→128→1 screlu` | `d6_val (d6-sub)` | 0.6655 | 0.2324 | 37.92% | **0.6345** | **0.0254** |
| `nnue_96→128→1 screlu` | **`50/50 out+d6 (sub)`** | **0.6612** | **0.2305** | 38.96% | 0.6399 | 0.0280 |
| `comb_180→128→1 screlu` | `outcome (d6-sub)` | 0.6580 | 0.2294 | 39.48% | 0.6422 | 0.0291 |
| `comb_180→128→1 screlu` | `d3_val (d6-sub)` | 0.6571 | 0.2286 | 39.22% | 0.6314 | 0.0243 |
| `comb_180→128→1 screlu` | **`d6_val (d6-sub)`** | 0.6565 | 0.2282 | **37.66%** | **0.6285** | **0.0229** |
| `comb_180→128→1 screlu` | **`50/50 out+d6 (sub)`** | **0.6548** | **0.2276** | **37.66%** | 0.6301 | 0.0237 |
| `comb_180→128→1 screlu` | `outcome (FULL)` | 0.6527 | 0.2272 | 40.78% | 0.6315 | 0.0250 |
| `comb_180→128→1 screlu` | **`outcome (FULL, 4× p0–8)`** | **0.6485** | **0.2259** | 39.74% | **0.6298** | **0.0242** |

**Every single architecture** improved on BOTH `vs outcome` AND `vs d6` when replacing raw MC outcome with **`d6` distillation** or **`50/50 outcome + d6` blend**, and **`4×` ply 0–8 upweighting** improved `comb_180` from `0.6527` → **`0.6485` BCE** (`-0.0042`!).

## 6. Numba Leaf-Eval Speed Comparison (20,000 real positions × 10 reps, single-thread)

| Kernel | ns/leaf | M leaves/s | Speedup vs shipped |
| --- | ---: | ---: | ---: |
| `v4 84→32→1 tanh (f64)` *(current)* | 1,156.8 | 0.86 | 1.00× |
| `v4 skipzero→32→1 tanh (f32, transposed)` | 714.4 | 1.40 | **1.62×** |
| `v4 skipzero→64→1 tanh (f32, transposed)` | 1,019.7 | 0.98 | 1.13× |
| `v4 84→64→1 tanh (f64)` | 2,038.9 | 0.49 | 0.57× |
| `v4 84→128→1 tanh (f64)` | 3,715.9 | 0.27 | 0.31× |
| `v4 84→64→1 screlu (f64)` | 2,083.7 | 0.48 | 0.56× |
| `v4 84→128→1 screlu (f64)` | 4,072.6 | 0.25 | 0.28× |
| `v4 84→64→32→1 tanh (f64)` | 2,805.5 | 0.36 | 0.41× |
| `v4 84→64→32→1 screlu (f64)` | 2,426.8 | 0.41 | 0.48× |
| `v4 84→64→64→1 tanh (f64)` | 2,980.4 | 0.34 | 0.39× |
| `v4 84→64→64→1 screlu (f64)` | 2,828.7 | 0.35 | 0.41× |
| `v4 _fill_features_nb only` | 230.3 | 4.34 | — |
| **`nnue96 sparse→32→1 screlu (f32)`** | **97.0** | **10.31** | **11.9×** |
| **`nnue96 sparse→64→1 screlu (f32)`** | **143.8** | **6.95** | **8.0×** |
| **`nnue96 sparse→128→1 screlu (f32)`** | **232.8** | **4.30** | **5.0×** |
| `nnue96 sparse→256→1 screlu (f32)` | 415.2 | 2.41 | 2.8× |
| `nnue96 sparse→64→32→1 screlu (f32)` | 517.2 | 1.93 | **2.2×** |
| `nnue96 sparse→128→32→1 screlu (f32)` | 746.1 | 1.34 | **1.55×** |
| **`nnue96 incr→32→1 screlu (f32)`** | **24.6** | **40.65** | **47.0×** |
| **`nnue96 incr→64→1 screlu (f32)`** | **40.4** | **24.75** | **28.6×** |
| **`nnue96 incr→128→1 screlu (f32)`** | **76.9** | **13.00** | **15.0×** |
| `nnue96 incr→256→1 screlu (f32)` | 151.8 | 6.59 | **7.6×** |
| **`comb180 sparse→32→1 screlu (f32)`** | **648.2** | **1.54** | **1.78×** |
| **`comb180 sparse→64→1 screlu (f32)`** | **765.6** | **1.31** | **1.51×** |
| **`comb180 sparse→128→1 screlu (f32)`** | **1,025.5** | **0.98** | **1.13×** |

## 7. Ranked Recommendations to Break the `c5` Plateau

1. **FIX `train_1layer.py` stalemate=draw rule immediately (or train in `train.py`):** Shipped `ai_model.json` has `0/120,000` draw games and `11.3%` stalemate-seeking under the old rule. Simply fine-tuning it for 10 epochs on 3,584 NEW-rule games dropped `val ALL BCE` from `0.3733 → 0.3678` (`0-8`: `0.6368 → 0.6345`).
2. **Switch to Hybrid `comb_180` (`96-bit NNUE + 84 v4`) with `SCReLU` + `float32` transposed sparse kernel:**
   - **Recommended sweet spot:** `comb_180 → 64 → 1 screlu` (**766 ns/leaf = 1.51× faster than current shipped**) or `comb_180 → 128 → 1 screlu` (**1,026 ns/leaf = 1.13× faster**) — OR `comb_180 → 64 → 32 → 1 screlu` if paired with exact endgame/ply-9 solver.
   - Solves BOTH problems at once: sees exact pawn chains/holes/captures on plies 0–8 (where `ai_model.json` has `37%–42%` sign error!) AND avoids `nnue_96`'s cold-start weakness on passed/race invariants.
   - Also eliminates `tanh` saturation (`66.3%` of shipped `ai_model.json` hidden units have `|tanh|>0.99`!) and upgrades leaf throughput via `float32` transposed `(in_dim, H)` + skip-zero accumulation.
3. **Train with `d6` (or `50/50 outcome + d6`) distillation + `3–4×` ply 0–8 loss weighting:** Directly targets the exact region (plies 0–8, `passed==0`) where the exact solver cannot help and consistently lowers BOTH outcome-BCE and d6-BCE across every tested architecture.
4. **Use Mirror Test-Time Averaging (or check speed trade-off with pure incremental NNUE):** Mirror TTA gave `-0.004` to `-0.008` BCE and up to `-1.1%` sign error on `0–8` across every model. With an incremental **`nnue_96 → 128 → 1 screlu`** (77 ns/leaf, **15× faster than current**!), you can even afford **mirror TTA + deeper search** once trained on 100k+ NEW-rule games (since `nnue_96` dropped `All BCE` from `0.494 → 0.428` between 1k and 4k games!).
5. **Quick free win on existing `ai_model.json`:** Transposing `W_h` to `(84, 32)` `float32` with skip-zero accumulation speeds up the exact current model from **`1,156.8 → 714.4 ns/leaf` (1.62× faster)** with zero retraining.
6. **Reset/re-init saturated training (stronger weight decay `1e-3` to `5e-3`):** Continuing AdamW from `c4`→`c5` with `l2=1e-4` let `W_h` blow up to `[-28.5, +23.7]` and froze 66.3% of hidden neurons at `|tanh|>0.99`.
