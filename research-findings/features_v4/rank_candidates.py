"""Rank candidate features by single-feature logistic-probe improvement."""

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

import candidates as cand
import probe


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
    print("loaded", len(train["y"]), len(val["y"]), len(test["y"]), len(ext["y"]),
          round(time.time() - t0, 1), flush=True)

    def fit_eval(cand_cols):
        c = None if cand_cols is None else train["cand"][:, cand_cols]
        X, yy = probe.augment_mirror(train["base"], c, train["y"])
        w, b = probe.fit_logistic(X, yy, epochs=35, batch_size=4096,
                                  lr=0.02, l2=1e-4, seed=0)
        out = {}
        for nm, ds in [("val", val), ("test", test), ("ext_d6", ext)]:
            cd = None if cand_cols is None else ds["cand"][:, cand_cols]
            ds2 = {"base": ds["base"], "y": ds["y"]}
            ll, br, _, _ = probe.evaluate(
                lambda M: probe.predict_logistic(w, b, M), ds2, cd
            )
            out[nm] = (ll, br)
        return out

    base_m = fit_eval(None)
    print("base", base_m, flush=True)
    results = {"base": {k: {"logloss": round(v[0], 5), "brier": round(v[1], 5)}
                        for k, v in base_m.items()},
               "single": []}
    for j, name in enumerate(cand.CANDIDATE_NAMES):
        t1 = time.time()
        m = fit_eval(np.asarray([j]))
        rec = {
            "idx": 77 + j,
            "name": name,
            "val": round(m["val"][0], 5),
            "test": round(m["test"][0], 5),
            "ext_d6": round(m["ext_d6"][0], 5),
            "delta_val": round(m["val"][0] - base_m["val"][0], 5),
            "delta_test": round(m["test"][0] - base_m["test"][0], 5),
            "delta_ext": round(m["ext_d6"][0] - base_m["ext_d6"][0], 5),
            "seconds": round(time.time() - t1, 1),
        }
        results["single"].append(rec)
        print(rec, flush=True)
    results["single"].sort(key=lambda r: r["delta_val"])
    (_HERE / "logistic_candidate_ranking.json").write_text(json.dumps(results, indent=2))
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
