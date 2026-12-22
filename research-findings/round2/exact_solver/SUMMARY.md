# Round 2 Research: Fast Exact Solver & DF-PN Improvements (Current Draw Rule)

**Scope:** Current working tree (`ai.py` + `ai_model.json`, 1-layer 84→32→1 shipped model, **no legal move / 0 pawns = draw (0.5)**). No project source files were edited; all scripts, caches (`numba_cache/`), and raw JSON/NPZ outputs live in `research-findings/round2/exact_solver/`. Ran with `NUMBA_NUM_THREADS=2`.

---

## 1. Current-Rule Audit (64 balanced `d6` games, 32 canonical openings × 2 colors)

- **Game outcomes (`audit_summary.json`):** `W=33, B=31, D=0 (0.0%)`, mean length `25.89` plies (`1,657` positions, `exact_gate=False`).
- **Proven draws exist & are blundered:** At plies 11 and 12, games 54 and 55 (symmetric opening pair) were **proven draws (`2/64 = 3.1%`)**, yet Black won both games at ply 28 (`draw_bl=0/2` at plies 11–12, blundered at ply 13+).
- **Exact solvability by ply (cold TT, `v1_mirror` iterative W/L/D):**

| Ply | @20k | @100k | @500k | @2M | W / D / L (solved @2M) | `d6` win blunders (→ loss) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.0% | 0.0% | 0.0% | 10.9% | 3 / 0 / 4 | **2 / 3 (66.7%)** |
| 6 | 0.0% | 0.0% | 10.9% | 29.7% | 18 / 0 / 1 | **5 / 18 (27.8%)** |
| 7 | 0.0% | 3.1% | 17.2% | 42.2% | 13 / 0 / 14 | **2 / 13 (15.4%)** |
| 8 | 3.1% | 14.1% | 35.9% | 75.0% | 32 / 0 / 16 | **5 / 32 (15.6%)** |
| 9 | 6.2% | 29.7% | 65.6% | 89.1% | 27 / 0 / 30 | **2 / 27 (7.4%)** |
| 10 | 31.2% | 50.0% | 84.4% | 96.9% | 36 / 0 / 26 | **5 / 36 (13.9%)** |
| 11 | 45.3% | 73.4% | 100.0% | 100.0% | 31 / 2 / 31 | **3 / 31 (9.7%)** |
| 12 | 60.9% | 92.2% | 100.0% | 100.0% | 34 / 2 / 28 | 0 / 34 (0.0%) |

- **Total `d6` win blunders across plies 5–12:** **24 / 194 (12.4%)**, including **15 / 160 (9.4%)** at plies 8–12 and **9 / 34 (26.5%)** at plies 5–7 where current `EXACT_GATE_MIN_PLY = 8` never even runs.
- Current `EXACT_GATE_NODE_BUDGET = 20_000` only solves 3.1% (ply 8), 6.2% (ply 9), and 31.2% (ply 10) cold.

---

## 2. Fresh-Process Warmup (`cache=True` Elimination of Compile Penalty)

Measured in fresh subprocesses (`bench_solvers.json`):

| Kernel | Fresh-process warmup | Speedup vs baseline |
|---|---:|---:|
| `ai._NB_EXACT_WIN` (recursive, uncached) | **2.2133 s** | 1.0× |
| `solve_iter` (`v1_iter_cached`) | **0.0821 s** | **27.0×** |
| `solve_iter_v3` (`v3_iter_cached`) | **0.0811 s** | **27.3×** |
| `dfpn_solve_wld` (`dfpn_iter_cached`) | **0.0772 s** | **28.7×** |

(Cold one-time disk-cache compile for all 3 iterative kernels combined was ~39 s on 2 threads; subsequent process startups load from cache in ~0.08 s.)

---

## 3. Solver Speed & Ablation (32 positions/ply, plies 5–10, cold TT)

| Variant | Nodes/s | p5 @200ms | p6 @20ms / 50ms / 200ms | p7 @20ms / 50ms / 200ms | p8 @20ms / 50ms / 200ms | p9 @20ms / 50ms / 200ms | p10 @20ms / 50ms / 200ms | p8 medN | p9 medN | p10 medN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (`_NB_EXACT_WIN`) | 6.95M | 0.0% | 0.0 / 0.0 / 9.4% | 6.2 / 9.4 / 31.2% | 18.8 / 28.1 / 71.9% | 43.8 / 59.4 / 87.5% | 75.0 / 84.4 / 93.8% | 366.7k | 153.7k | 49.2k |
| `v1_clean` (iter, clean TT) | **19.73M** | 0.0% | 3.1 / 9.4 / 9.4% | 9.4 / 34.4 / 34.4% | 40.6 / 71.9 / 71.9% | 62.5 / 87.5 / 87.5% | 87.5 / 96.9 / 96.9% | 339.5k | 148.2k | 49.0k |
| `v1_mirror` (+ H-mirror) | 18.04M | 0.0% | 0.0 / 9.4 / 9.4% | 9.4 / 34.4 / 34.4% | 37.5 / 68.8 / 71.9% | 65.6 / 87.5 / 87.5% | 84.4 / 93.8 / 96.9% | 339.5k | 148.2k | 49.0k |
| `v1_unstop` (+ safe unstop) | 9.97M | 0.0% | 12.5 / 31.2 / 31.2% | 15.6 / 34.4 / 59.4% | 46.9 / 75.0 / 90.6% | 78.1 / 90.6 / 96.9% | 87.5 / 96.9 / 100.0% | 180.8k | 73.5k | 26.4k |
| `v3_2bucket` (+ 2-bucket TT) | 7.32M | 0.0% | 0.0 / 18.8 / 31.2% | 15.6 / 34.4 / 59.4% | 46.9 / 71.9 / 90.6% | 71.9 / 90.6 / 96.9% | 90.6 / 96.9 / 100.0% | 180.7k | 73.5k | 26.4k |
| `v3_all` (+ killer/hist/passer) | 7.83M | 6.2% | 12.5 / **34.4** / 50.0% | 34.4 / 62.5 / 75.0% | 71.9 / 81.2 / **96.9%** | 90.6 / 96.9 / **100.0%** | 96.9 / **100.0%** / 100.0% | 81.9k | 25.6k | 9.3k |
| `solve_best` (1-bkt, no mir, fast unstop+ord) | 11.22M | 0.0% | 12.5 / 31.2 / 34.4% | **37.5 / 65.6 / 81.2%** | **75.0 / 90.6** / 93.8% | **93.8 / 100.0 / 100.0%** | **96.9 / 100.0 / 100.0%** | 82.2k | 33.7k | 13.9k |
| `dfpn_win` (2-bkt, mir, ε=1/16) | 1.30M | 15.6% | 6.2 / 15.6 / 56.2% | 12.5 / 34.4 / 62.5% | 37.5 / 59.4 / 93.8% | 65.6 / 84.4 / 100.0% | 84.4 / 93.8 / 100.0% | 54.8k | 23.3k | 9.6k |
| `dfpn_wld` (full 3-valued) | 1.35M | 3.1% | 6.2 / 18.8 / 53.1% | 9.4 / 31.2 / 53.1% | 34.4 / 46.9 / 87.5% | 62.5 / 71.9 / 96.9% | 78.1 / 93.8 / 100.0% | 83.5k | 23.3k | 15.8k |
| **`dfpn_fast_win`** (1-bkt dual-slot, no mir, ε=2/16) | 1.90M | **28.1%** | 6.2 / 15.6 / **62.5%** | 18.8 / 37.5 / 71.9% | 43.8 / 68.8 / **96.9%** | 78.1 / 87.5 / **100.0%** | 93.8 / **100.0%** / 100.0% | **50.8k** | **19.8k** | **9.2k** |
| `dfpn_fast_wld` | 1.85M | 3.1% | 6.2 / 15.6 / 53.1% | 12.5 / 37.5 / 65.6% | 37.5 / 62.5 / 90.6% | 65.6 / 81.2 / 93.8% | 90.6 / 96.9 / 100.0% | 75.1k | 20.8k | 14.4k |

### Key Ablation Takeaways
- **Iterative + preallocated `moves_stack`** (`baseline` → `v1_clean`): **2.84× higher n/s** (`6.95M → 19.73M`) by eliminating recursion and per-node `_np.empty((64, 3))` allocations.
- **Bug fix (collision move hint at `ai.py:2442`)**: Baseline uses `tt_move[idx]` even on hash collision; fixing it reduced median nodes immediately (p7: `667k → 603k`, p8: `367k → 340k`).
- **Stalemate-safe unstoppable-passer cutoff** (`v1_mirror` → `v1_unstop`): **~2.0× fewer nodes** at plies 8–10 (p8: `340k → 181k`, p9: `148k → 73.5k`, p10: `49k → 26.4k`).
- **Killer / history / passed-pawn / race move ordering** (`v3_2bucket` → `v3_all`): **2.2–2.9× further node cut** — total **5.3–6.0× fewer nodes than baseline** at plies 9–10 (`@20k` p10: `34.4% → 68.8%`; `@50ms` p7: `9.4% → 62.5%`).
- **DF-PN (`dfpn_fast_win`)**: **5.5× more solved at p5 @500k nodes** (`34.4%` vs `v3_all` `6.2%`, baseline `0.0%`), and wins wall-time at plies 5 (`28.1%` @200ms) and 6 (`62.5%` @200ms). Combining `v3`/`solve_best` (fast first pass) → `dfpn_fast` (hard early positions) gets the best of both worlds.
- **Negatives / skip for cold single-position solving:**
  - *Horizontal-mirror canonicalization:* **-8.6% n/s** with ~0% node savings inside asymmetric midgame proofs (`339,535 → 339,518` at p8). Keep only if building a persistent cross-opening tablebase.
  - *2-bucket TT at 1M entries:* ~0% node savings under 500k–1M budgets, **-26% n/s** vs 1-bucket direct-mapped (`9.97M → 7.32M`).
- **DF-PN `eps_num` sensitivity** (plies 5–8): `eps_num = 2` (1+2/16 = 1.125) and `4` (1.25) outperformed `eps_num = 0` on wall-time (`p7@200ms`: `65.6% → 68.8%–75.0%`, `p8@200ms`: `93.8% → 96.9%`).

---

## 4. Soundness Verification

All variants (`baseline`, `v1_clean`, `v1_mirror`, `v1_unstop`, `v3_all`, `solve_best`, `dfpn_wld`, `dfpn_win`, `dfpn_fast_wld`, `dfpn_fast_win`) passed **100%** with zero disagreements:
- `108` crafted/random edge cases (`98` verified against independent pure-Python exact W/L/D minimax `py_exact_wld`), including 0-pawn draws, stalemates, unstoppable-passer stalemate traps (2-move and 3+-move), double-push EP traps, and EP stalemate escapes.
- `323` real midgame/endgame game positions from `audit_games_d6_64.npz` (+ `200` labeled game positions for `solve_best` and `dfpn_fast_wld`).
- `822` proven winning moves checked legal with child exact value `-1`; `4` proven drawing moves checked legal with child exact value `0`.

---

## 5. Match Results (balanced 32 canonical openings × 2 colors = 64 games, current `ai.py` + `ai_model.json`)

### Ablation Matches (`matches_64.json`, fixed `d6`)

| Matchup | W-D-L | Score (95% Wilson CI) | A exact wins / draws | A exact time (64g) |
|---|---:|---:|---:|---:|
| `base_w_p8_20k` vs `nogate` | 34-0-30 | 53.1% [41.1, 64.8] | 313w / 0d | 0.39 s |
| `v3_w_p8_20k` vs `base_w_p8_20k` | 33-0-31 | 51.6% [39.6, 63.4] | 299w / 0d | 0.28 s |
| `v3_wd_p6_200k` vs `base_w_p8_20k` | 37-0-27 | 57.8% [45.6, 69.1] | 397w / 3d | 2.06 s |
| **`v3_wd_p5_500k` vs `base_w_p8_20k`** | **40-0-24** | **62.5% [50.3, 73.3]** | **438w / 5d** | **5.77 s** |
| **`v3_wd_p5_500k` vs `nogate`** | **40-0-24** | **62.5% [50.3, 73.3]** | **438w / 5d** | **6.35 s** |
| `dfpn_w_p6_200k` vs `base_w_p8_20k` | 39-0-25 | 60.9% [48.7, 71.9] | 385w / 0d | 8.94 s |
| **`dfpn_wd_p5_500k` vs `nogate`** | **43-0-21** | **67.2% [55.0, 77.4]** | **448w / 4d** | **27.60 s** |

### Cross-Depth & Hybrid Confirmation (`matches_confirm.json`, vs shipped `base_p8_20k`)

| Matchup | W-D-L | Score (95% Wilson CI) | A wins / draws (saved) | A exact / search time |
|---|---:|---:|---:|---:|
| **`v3_wd_p5_500k_d5` vs `base_p8_20k_d5`** | **46-0-18** | **71.9% [59.9, 81.4]** | 512w / 0d (0) | 5.26s / 1.27s |
| **`v3_wd_p5_500k_d6` vs `base_p8_20k_d6`** | **40-1-23** | **63.3% [51.0, 74.0]** | 438w / 10d (**2 saved!**) | 5.86s / 4.02s |
| **`v3_wd_p5_500k_d7` vs `base_p8_20k_d7`** | **41-0-23** | **64.1% [51.8, 74.7]** | 460w / 0d (0) | 6.44s / 12.10s |
| **`dfpn_fast_p5_400k_d6` vs `base_p8_20k_d6`** | **43-0-21** | **67.2% [55.0, 77.4]** | 437w / 0d (0) | 16.31s / 4.26s |
| **`hybrid_wd_p5_500k_d6` vs `base_p8_20k_d6`** | **43-0-21** | **67.2% [55.0, 77.4]** | **479w** / 4d (0) | 16.23s / 3.71s |
| `hybrid_wd_p5_500k_50ms` vs `base_p8_20k_50ms` (32g) | 17-0-15 | 53.1% [36.4, 69.1] | 211w / 0d (0) | 8.52s / 8.44s |

- **Draw-preserving override caveat:** Using `score < 0.5` triggered **0** overrides in `matches_64.json` (because `d6` often thinks a drawn position is ≥ 0.5). Checking the chosen move's child directly (`cres == 1` → swap to proven drawing move) in `exp4_confirm.py` caught **2 losing blunders in proven-drawn positions** and turned `40-0-24` into `40-1-23` (**63.3%**).
- **Time-limited note:** `hybrid_wd_p5_500k_50ms` gave exact solving outside the 50 ms cap and only had 32 games (wide CI [36.4, 69.1]). At shipped **3.0 s/move**, 500k nodes takes only **~64 ms (`v3_all`, 2%)** or **~210 ms (`dfpn_fast`, 7%)** — cooperative cancellation via `control[0]` should be checked periodically inside the iterative loop.

---

## 6. Ranked Highest-ROI Recommendations (exact `ai.py` locations)

1. **Replace recursive uncached `_NB_EXACT_WIN` with an iterative `cache=True` W/L/D solver + fix hash-collision hint bug** (`ai.py:2408-2514`, `ai.py:3099-3137`):
   - Preallocate `moves_stack` (eliminates per-node `_np.empty((64, 3))` at `ai.py:2443`), drop recursion so `cache=True` works (warmup **2.21 s → 0.08 s, 27× faster**, raw speed **6.95M → 19.73M n/s, 2.84× faster**).
   - Remove line `ai.py:2442` (`move_code = tt_move[idx]` on hash collision).
   - Skip horizontal mirroring and 2-bucket TT for cold single-position solving (both were net negative on wall-time).

2. **Add stalemate-safe unstoppable-passer cutoff + killer/history/passed-pawn move ordering** (`ai.py:2425-2470`):
   - Keep `ai.py:1503-1506`'s rule safety: `own_best == 1` always wins; `own_best == 2` iff opponent has legal move after pushing 1 square; `own_best >= 3` iff opponent has a free passer with no pawns directly below, no `us` pawn in `_PASSED_BEHIND_NP[q]`, and `q_min_moves >= own_best`.
   - Combined with killer/history/passed-pawn/race ordering: **5.3–6.0× fewer nodes** at plies 9–10 (`solve_best` reaches **11.22M n/s**, **100% solved in ≤50 ms** at plies 9–10, **90.6%** at ply 8).

3. **Lower `EXACT_GATE_MIN_PLY` from `8` → `5` and raise `EXACT_GATE_NODE_BUDGET` from `20_000` → `500_000` (with `control[0]` time check)** (`ai.py:1276-1277`, `ai.py:3578-3580`):
   - Directly targets the **9/34 (26.5%)** `d6` win blunders at plies 5–7 and raises ply 8–10 solve rates from **3–31% → 65–100%**.
   - Measured **+12.5 to +21.9 pp** vs shipped `base_p8_20k` across `d5` (**71.9%**, CI [59.9, 81.4]), `d6` (**63.3%**, CI [51.0, 74.0]), and `d7` (**64.1%**, CI [51.8, 74.7]).

4. **Add lean 1-bucket dual-kind DF-PN fallback (`dfpn_fast_kind`) for unresolved ply 5–7 positions** (`ai.py:3152-3240`):
   - Run fast iterative W/L/D up to ~50k nodes (~5 ms); if unresolved at ply 5–8 and `time_limit` allows (e.g., shipped 3.0 s/move), fall back to `dfpn_fast` (~200 ms / 400k nodes, `eps_num=2`).
   - Best measured `d6` result: **43–0–21 (67.2%, CI [55.0, 77.4])** vs shipped `base_p8_20k` (479 proven wins vs ~313).

5. **Sound draw-preserving fallback (`result == 0`) via child-loss check** (`ai.py:3152-3240`, `ai.py:3345-3360`):
   - Return `(result, move)` instead of win-only. When `result == 0` (proven draw), verify the search's chosen move's child is not winning for opponent (`cres == 1`); if it is, play the solver's proven drawing move. Avoids throwing away rare proven draws (`save=2`, converted 1 game into a draw in `d6` confirmation) without hurting opportunistic play when opponent may blunder.

*(Note: `_NB_REMAINING_BOUND` is already integrated at `ai.py:2921` inside `_NB_CHOOSE_PLAY`.)*
