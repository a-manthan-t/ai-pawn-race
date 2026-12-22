"""Test minimal candidate subsets with logistic and warm-start MLP probes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import candidates as cand
import probe

MIRROR_74 = np.asarray(
    [(7 - (i // 4)) * 4 + (i % 4) for i in range(32)] + list(range(32, 74)),
    dtype=np.int64,
)


def main():
    t0 = time.time()
    src = _HERE / "flat_d3_rand4.npz"
    dmeta = np.load(src)
    n_games = int(dmeta["game_ids"].max()) + 1
    rng = np.random.default_rng(123)
    perm = rng.permutation(n_games)
    n_val = int(0.1 * n_games)
    n_test = int(0.1 * n_games)
    val_games = set(int(x) for x in perm[:n_val])
    test_games = set(int(x) for x in perm[n_val:n_val + n_test])
    train_games = set(int(x) for x in perm[n_val + n_test:])
    train = probe.build_canonical_dataset(src, train_games)
    val = probe.filter_unseen(probe.build_canonical_dataset(src, val_games), train["keys"])
    test = probe.filter_unseen(probe.build_canonical_dataset(src, test_games), train["keys"])
    ext = probe.filter_unseen(
        probe.build_canonical_dataset(_HERE / "flat_d6_1024.npz"), train["keys"]
    )
    unique_idx = np.asarray([i for i in range(77) if i not in (53, 54, 55)])
    model = ai.ValueNetwork.load(_ROOT / "ai_model.json")
    W0 = np.asarray(model.hidden_weights, dtype=np.float64)
    b0 = np.asarray(model.hidden_bias, dtype=np.float64)
    Wo0 = np.asarray(model.output_weights, dtype=np.float64)
    bo0 = float(model.output_bias)

    top3 = ["own_unstoppable", "opp_unstoppable", "own_best_attacked_progress"]
    top6 = top3 + ["own_second_max", "opp_second_max", "opp_two_away"]
    top8 = top6 + ["own_clear_race_wins", "own_passed_clean"]
    top10 = top8 + ["opp_immobile", "opp_best_attacked_progress"]
    sel18 = [
        "own_second_max", "opp_second_max",
        "own_two_away", "opp_two_away",
        "own_blocked_by_own", "opp_blocked_by_own",
        "own_passed_progress_sum", "opp_passed_progress_sum",
        "own_passed_clean", "opp_passed_clean",
        "own_best_attacked_progress", "opp_best_attacked_progress",
        "own_clear_race_wins", "own_unstoppable", "opp_unstoppable",
        "own_immobile", "opp_immobile",
        "own_headon_locks",
    ]
    configs = {
        "base": (False, []),
        "base74": (True, []),
        "base74_top3": (True, top3),
        "base74_top6": (True, top6),
        "base74_top8": (True, top8),
        "base74_top10": (True, top10),
        "base74_sel18": (True, sel18),
        "base_all": (False, list(cand.CANDIDATE_NAMES)),
    }

    def inputs_for(ds, use74, names):
        base = ds["base"][:, unique_idx] if use74 else ds["base"]
        mir = MIRROR_74 if use74 else probe.MIRROR_IDX
        c = None
        if names:
            idx = np.asarray([cand.CANDIDATE_NAMES.index(n) for n in names])
            c = ds["cand"][:, idx]
        return base, c, ds["y"], mir

    def eval_pred(pred, kind, use74, names):
        out = {}
        for nm, ds in [("val", val), ("test", test), ("ext_d6", ext)]:
            base, c, y, mir = inputs_for(ds, use74, names)
            ll, br, _, _ = probe.evaluate(pred, {"base": base, "y": y}, c, mir)
            out[nm] = (ll, br)
        return out

    results = {}
    for kind, (use74, names) in configs.items():
        t1 = time.time()
        base, c, y, mir = inputs_for(train, use74, names)
        X, yy = probe.augment_mirror(base, c, y, mir)
        # logistic
        w, b = probe.fit_logistic(X, yy, epochs=35, batch_size=4096, lr=0.02, l2=1e-4, seed=0)
        lm = eval_pred(lambda M: probe.predict_logistic(w, b, M), kind, use74, names)
        # warm-start MLP
        d = X.shape[1]
        W_init = np.zeros((W0.shape[0], d), dtype=np.float64)
        base_d = 74 if use74 else 77
        W_init[:, :base_d] = W0[:, unique_idx] if use74 else W0
        mlp_seeds = []
        for s in range(3):
            params = probe.fit_mlp(
                X, yy, hidden=32, epochs=10, batch_size=1024, lr=0.001,
                l2=1e-4, seed=s, init_params=(W_init, b0, Wo0, bo0),
            )
            mm = eval_pred(lambda M, params=params: probe.predict_mlp(params, M), kind, use74, names)
            mlp_seeds.append(mm)
        agg = {}
        for nm in ("val", "test", "ext_d6"):
            agg[nm] = {
                "logistic_logloss": round(lm[nm][0], 5),
                "logistic_brier": round(lm[nm][1], 5),
                "mlp_logloss": round(float(np.mean([m[nm][0] for m in mlp_seeds])), 5),
                "mlp_logloss_std": round(float(np.std([m[nm][0] for m in mlp_seeds])), 5),
                "mlp_brier": round(float(np.mean([m[nm][1] for m in mlp_seeds])), 5),
            }
        results[kind] = {
            "dim": int(d), "candidates": names, "metrics": agg,
            "seconds": round(time.time() - t1, 1),
        }
        print(kind, "dim", d, agg, f"({round(time.time()-t1,1)}s)", flush=True)

    (_HERE / "probe_minimal.json").write_text(json.dumps({
        "note": "logistic 35 epochs seed0; warm-start MLP 10 epochs seeds0-2; canonical d3_rand4 split; ext_d6 held-out",
        "configs": results,
    }, indent=2))
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
