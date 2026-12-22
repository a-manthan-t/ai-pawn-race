"""Steps 3, 4 & 5: Controlled Architecture, Activation, Feature & Target Probes.

Runs strictly on the shared game-split dataset.npz from exp_step1_2_data.py.
Saves results solely under research-findings/round2/model_train/.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUT_DIR / "numba_cache"))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import ai
import train

_MIRROR_V4 = train._MIRROR_IDX.astype(np.int64)


def extract_nnue_features(
    us: np.ndarray, them: np.ndarray, ep: np.ndarray, include_ep: bool = False
) -> np.ndarray:
    """Extract binary pawn piece-square features on ranks 2..7 (bits 8..55).

    Returns float32 array of shape (N, 96) or (N, 104) with 8 canonical EP-file bits.
    """
    n = len(us)
    dim = 104 if include_ep else 96
    out = np.zeros((n, dim), dtype=np.float32)
    shifts = np.arange(8, 56, dtype=np.uint64)
    own_bits = ((us[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    opp_bits = ((them[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    out[:, :48] = own_bits
    out[:, 48:96] = opp_bits
    if include_ep:
        # Canonical ep is always on rank 6 (bits 40..47) when capturable.
        ep_shifts = np.arange(40, 48, dtype=np.uint64)
        ep_bits = ((ep[:, None] >> ep_shifts[None, :]) & np.uint64(1)).astype(np.float32)
        out[:, 96:104] = ep_bits
    return out


def build_nnue_mirror_idx(include_ep: bool = False) -> np.ndarray:
    idx = []
    for base in (0, 48):
        for r in range(6):
            for f in range(8):
                idx.append(base + r * 8 + (7 - f))
    if include_ep:
        for f in range(8):
            idx.append(96 + (7 - f))
    return np.asarray(idx, dtype=np.int64)


def act_forward_and_deriv(z: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "tanh":
        a = np.tanh(z)
        return a, 1.0 - a * a
    if kind == "relu":
        a = np.maximum(0.0, z)
        return a, (z > 0.0).astype(np.float32)
    if kind == "crelu":
        a = np.clip(z, 0.0, 1.0)
        return a, ((z > 0.0) & (z < 1.0)).astype(np.float32)
    if kind == "screlu":
        c = np.clip(z, 0.0, 1.0)
        return c * c, 2.0 * c * ((z > 0.0) & (z < 1.0)).astype(np.float32)
    if kind == "silu":
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        a = z * s
        return a, s + a * (1.0 - s)
    raise ValueError(f"unknown activation: {kind}")


def act_forward(z: np.ndarray, kind: str) -> np.ndarray:
    if kind == "tanh":
        return np.tanh(z)
    if kind == "relu":
        return np.maximum(0.0, z)
    if kind == "crelu":
        return np.clip(z, 0.0, 1.0)
    if kind == "screlu":
        c = np.clip(z, 0.0, 1.0)
        return c * c
    if kind == "silu":
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return z * s
    raise ValueError(f"unknown activation: {kind}")


def sigmoid_f32(logits: np.ndarray) -> np.ndarray:
    out = np.empty_like(logits)
    pos = logits >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(logits[pos], 0.0, 40.0)))
    ex = np.exp(np.clip(logits[~pos], -40.0, 0.0))
    out[~pos] = ex / (1.0 + ex)
    return out


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    p = np.clip(pred.astype(np.float64), 1e-7, 1.0 - 1e-7)
    t = target.astype(np.float64)
    bce = -float(np.mean(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)))
    mse = float(np.mean((pred.astype(np.float64) - t) ** 2))
    dec = t != 0.5
    sign_err = (
        float(np.mean((pred[dec] >= 0.5) != (t[dec] > 0.5)))
        if np.any(dec)
        else float("nan")
    )
    return {"bce": bce, "mse": mse, "sign_err": sign_err}


class FastMLP:
    """Arbitrary-depth MLP (0, 1, or 2 hidden layers) trained with float32 AdamW."""

    def __init__(
        self,
        in_dim: int,
        hidden: tuple[int, ...],
        act: str,
        seed: int = 42,
    ):
        self.in_dim = in_dim
        self.hidden = hidden
        self.act = act
        rng = np.random.default_rng(seed)
        dims = [in_dim, *hidden, 1]
        self.Ws: list[np.ndarray] = []
        self.bs: list[np.ndarray] = []
        for idx in range(len(dims) - 1):
            d_in, d_out = dims[idx], dims[idx + 1]
            if idx < len(dims) - 2 and act in ("relu", "silu", "crelu", "screlu"):
                scale = math.sqrt(2.0 / d_in) if act != "screlu" else math.sqrt(2.0 / d_in)
            else:
                scale = math.sqrt(2.0 / (d_in + d_out))
            self.Ws.append(rng.normal(0.0, scale, size=(d_out, d_in)).astype(np.float32))
            b_init = np.zeros(d_out, dtype=np.float32)
            if idx < len(dims) - 2 and act in ("crelu", "screlu"):
                # Center pre-activations inside [0, 1] active zone initially.
                b_init[:] = 0.5
            self.bs.append(b_init)

    def n_params(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.Ws, self.bs))

    def predict(self, X: np.ndarray) -> np.ndarray:
        a = X
        n_layers = len(self.Ws)
        for i in range(n_layers):
            z = a @ self.Ws[i].T + self.bs[i]
            if i < n_layers - 1:
                a = act_forward(z, self.act)
            else:
                return sigmoid_f32(z[:, 0])
        raise RuntimeError("unreachable")

    def copy_params(self):
        return [w.copy() for w in self.Ws], [b.copy() for b in self.bs]

    def set_params(self, state):
        ws, bs = state
        self.Ws = [w.copy() for w in ws]
        self.bs = [b.copy() for b in bs]

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        *,
        sample_w: np.ndarray | None = None,
        epochs: int = 25,
        batch_size: int = 256,
        lr: float = 3e-3,
        wd: float = 1e-3,
        seed: int = 42,
        val_mask_08: np.ndarray | None = None,
    ) -> dict[str, object]:
        rng = np.random.default_rng(seed)
        n = len(X_tr)
        mW = [np.zeros_like(w) for w in self.Ws]
        vW = [np.zeros_like(w) for w in self.Ws]
        mb = [np.zeros_like(b) for b in self.bs]
        vb = [np.zeros_like(b) for b in self.bs]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        n_layers = len(self.Ws)
        total_steps = epochs * ((n + batch_size - 1) // batch_size)

        best_val_bce = float("inf")
        best_state = self.copy_params()
        best_epoch = 0

        t0 = time.monotonic()
        for ep in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_tr[idx]
                yb = y_tr[idx]
                bsz = len(idx)

                # Forward
                acts = [xb]
                derivs = []
                for i in range(n_layers):
                    z = acts[-1] @ self.Ws[i].T + self.bs[i]
                    if i < n_layers - 1:
                        a, d = act_forward_and_deriv(z, self.act)
                        acts.append(a)
                        derivs.append(d)
                    else:
                        prob = sigmoid_f32(z[:, 0])

                delta = (prob - yb)[:, None]
                if sample_w is not None:
                    wb = sample_w[idx][:, None]
                    delta = delta * wb
                    inv_n = np.float32(1.0 / max(float(np.sum(wb)), 1e-6))
                else:
                    inv_n = np.float32(1.0 / bsz)

                # Backward
                gW = [None] * n_layers
                gb = [None] * n_layers
                for i in range(n_layers - 1, -1, -1):
                    gW[i] = (delta.T @ acts[i]) * inv_n
                    gb[i] = np.sum(delta, axis=0) * inv_n
                    if i > 0:
                        delta = (delta @ self.Ws[i]) * derivs[i - 1]

                # AdamW step with cosine LR
                step += 1
                prog = step / max(total_steps, 1)
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                lr_t = np.float32(cur_lr * math.sqrt(bc2) / bc1)
                decay = np.float32(1.0 - cur_lr * wd)
                for i in range(n_layers):
                    mW[i] *= beta1
                    mW[i] += (1.0 - beta1) * gW[i]
                    vW[i] *= beta2
                    vW[i] += (1.0 - beta2) * (gW[i] * gW[i])
                    self.Ws[i] *= decay
                    self.Ws[i] -= lr_t * mW[i] / (np.sqrt(vW[i]) + eps)

                    mb[i] *= beta1
                    mb[i] += (1.0 - beta1) * gb[i]
                    vb[i] *= beta2
                    vb[i] += (1.0 - beta2) * (gb[i] * gb[i])
                    self.bs[i] -= lr_t * mb[i] / (np.sqrt(vb[i]) + eps)

            p_val = self.predict(X_val)
            m_all = compute_metrics(p_val, y_val)
            if m_all["bce"] < best_val_bce:
                best_val_bce = m_all["bce"]
                best_state = self.copy_params()
                best_epoch = ep + 1

        wall = time.monotonic() - t0
        self.set_params(best_state)
        p_val = self.predict(X_val)
        m_all = compute_metrics(p_val, y_val)
        m_08 = compute_metrics(p_val[val_mask_08], y_val[val_mask_08]) if val_mask_08 is not None else None
        return {
            "params": self.n_params(),
            "best_epoch": best_epoch,
            "wall_s": wall,
            "val_all": m_all,
            "val_0_8": m_08,
        }


def main() -> None:
    data = np.load(OUT_DIR / "dataset.npz")
    us = data["us"]
    them = data["them"]
    ep = data["ep"]
    v4 = data["feats"].astype(np.float32)
    outcome = data["outcome"].astype(np.float32)
    d3 = data["d3"].astype(np.float32)
    d6 = data["d6"].astype(np.float32)
    net_shipped = data["net"].astype(np.float32)
    ply = data["ply"].astype(np.int32)
    is_val = data["is_val"].astype(bool)
    is_tr = ~is_val

    print("Extracting NNUE binary features...", flush=True)
    nnue96 = extract_nnue_features(us, them, ep, include_ep=False)
    nnue104 = extract_nnue_features(us, them, ep, include_ep=True)
    comb180 = np.concatenate([nnue96, v4], axis=1)
    comb188 = np.concatenate([nnue104, v4], axis=1)

    mirror_n96 = build_nnue_mirror_idx(include_ep=False)
    mirror_n104 = build_nnue_mirror_idx(include_ep=True)
    mirror_c180 = np.concatenate([mirror_n96, 96 + _MIRROR_V4])
    mirror_c188 = np.concatenate([mirror_n104, 104 + _MIRROR_V4])

    feat_sets = {
        "v4_84": (v4, _MIRROR_V4),
        "nnue_96": (nnue96, mirror_n96),
        "nnue_104": (nnue104, mirror_n104),
        "comb_180": (comb180, mirror_c180),
        "comb_188": (comb188, mirror_c188),
    }

    val_mask_08 = ply[is_val] <= 8
    y_val_all = outcome[is_val]
    shipped_all = compute_metrics(net_shipped[is_val], y_val_all)
    shipped_08 = compute_metrics(net_shipped[is_val][val_mask_08], y_val_all[val_mask_08])
    print(f"Baseline shipped ai_model.json (OLD rule trained):")
    print(f"  val ALL: BCE={shipped_all['bce']:.4f} MSE={shipped_all['mse']:.4f} sign_err={100*shipped_all['sign_err']:.2f}%")
    print(f"  val 0-8: BCE={shipped_08['bce']:.4f} MSE={shipped_08['mse']:.4f} sign_err={100*shipped_08['sign_err']:.2f}%\n", flush=True)

    # Mirror-augmented train targets
    y_tr_aug = np.concatenate([outcome[is_tr], outcome[is_tr]], axis=0)
    ply_tr_aug = np.concatenate([ply[is_tr], ply[is_tr]], axis=0)

    def make_aug(X: np.ndarray, midx: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sub = X[mask]
        return np.concatenate([sub, sub[:, midx]], axis=0)

    results = {
        "shipped_baseline": {"val_all": shipped_all, "val_0_8": shipped_08},
        "step3_arch_act": [],
        "step4_features": [],
        "step5_targets": [],
        "tta_check": {},
    }

    # ---------- STEP 3: Architecture & Activation probes on v4_84 ----------
    print("=== Step 3: Architecture & Activation probes (v4_84, mirror-aug, outcome target) ===", flush=True)
    Xtr_v4 = make_aug(v4, _MIRROR_V4, is_tr)
    Xva_v4 = v4[is_val]
    step3_configs = [
        ("84->32->1 tanh", (32,), "tanh", 3e-3, 1e-3, 25),
        ("84->64->1 tanh", (64,), "tanh", 3e-3, 1e-3, 25),
        ("84->128->1 tanh", (128,), "tanh", 2.5e-3, 1e-3, 25),
        ("84->64->32->1 tanh", (64, 32), "tanh", 2.5e-3, 1e-3, 25),
        ("84->64->64->1 tanh", (64, 64), "tanh", 2.5e-3, 1e-3, 25),
        ("84->64->1 relu", (64,), "relu", 3e-3, 1e-3, 25),
        ("84->64->1 crelu", (64,), "crelu", 3e-3, 1e-3, 25),
        ("84->64->1 screlu", (64,), "screlu", 3e-3, 1e-3, 25),
        ("84->128->1 screlu", (128,), "screlu", 2.5e-3, 1e-3, 25),
        ("84->64->32->1 screlu", (64, 32), "screlu", 2.5e-3, 1e-3, 25),
        ("84->64->1 silu", (64,), "silu", 3e-3, 1e-3, 25),
    ]
    print(f"{'Model':24s} | {'Params':>6s} | {'0-8 BCE':>7s} | {'0-8 MSE':>7s} | {'0-8 Err':>7s} | {'All BCE':>7s} | {'All MSE':>7s} | {'All Err':>7s} | {'Ep':>2s} | {'s':>4s}", flush=True)
    for label, hid, act, lr, wd, epochs in step3_configs:
        m = FastMLP(84, hid, act, seed=42)
        res = m.fit(
            Xtr_v4, y_tr_aug, Xva_v4, y_val_all,
            epochs=epochs, batch_size=256, lr=lr, wd=wd, seed=42,
            val_mask_08=val_mask_08,
        )
        res["label"] = label
        res["arch"] = list(hid)
        res["act"] = act
        results["step3_arch_act"].append(res)
        m08, ma = res["val_0_8"], res["val_all"]
        print(
            f"{label:24s} | {res['params']:6d} | {m08['bce']:7.4f} | {m08['mse']:7.4f} | {100*m08['sign_err']:6.2f}% | "
            f"{ma['bce']:7.4f} | {ma['mse']:7.4f} | {100*ma['sign_err']:6.2f}% | {res['best_epoch']:2d} | {res['wall_s']:4.1f}",
            flush=True,
        )

    # ---------- STEP 4: Feature / Representation probes ----------
    print("\n=== Step 4: Feature / Representation probes (mirror-aug, outcome target) ===", flush=True)
    step4_configs = [
        ("v4_84 -> 1 (linear)", "v4_84", (), "tanh", 5e-3, 1e-4, 25),
        ("nnue_96 -> 1 (linear)", "nnue_96", (), "tanh", 5e-3, 1e-4, 25),
        ("comb_180 -> 1 (linear)", "comb_180", (), "tanh", 5e-3, 1e-4, 25),
        ("v4_84 -> 64 -> 1 screlu", "v4_84", (64,), "screlu", 3e-3, 1e-3, 25),
        ("nnue_96 -> 32 -> 1 tanh", "nnue_96", (32,), "tanh", 3e-3, 2e-3, 25),
        ("nnue_96 -> 64 -> 1 screlu", "nnue_96", (64,), "screlu", 3e-3, 2e-3, 25),
        ("nnue_96 -> 128 -> 1 screlu", "nnue_96", (128,), "screlu", 2.5e-3, 2e-3, 25),
        ("nnue_96 -> 256 -> 1 screlu", "nnue_96", (256,), "screlu", 2e-3, 3e-3, 25),
        ("nnue_104 -> 128 -> 1 screlu", "nnue_104", (128,), "screlu", 2.5e-3, 2e-3, 25),
        ("nnue_104 -> 64->32->1 screlu", "nnue_104", (64, 32), "screlu", 2.5e-3, 2e-3, 25),
        ("comb_180 -> 64 -> 1 tanh", "comb_180", (64,), "tanh", 2.5e-3, 2e-3, 25),
        ("comb_180 -> 64 -> 1 screlu", "comb_180", (64,), "screlu", 2.5e-3, 2e-3, 25),
        ("comb_180 -> 128 -> 1 screlu", "comb_180", (128,), "screlu", 2e-3, 3e-3, 25),
        ("comb_180 -> 64->32->1 screlu", "comb_180", (64, 32), "screlu", 2e-3, 3e-3, 25),
        ("comb_188 -> 128 -> 1 screlu", "comb_188", (128,), "screlu", 2e-3, 3e-3, 25),
    ]
    print(f"{'Model':28s} | {'Params':>6s} | {'0-8 BCE':>7s} | {'0-8 MSE':>7s} | {'0-8 Err':>7s} | {'All BCE':>7s} | {'All MSE':>7s} | {'All Err':>7s} | {'Ep':>2s} | {'s':>4s}", flush=True)
    saved_models = {}
    for label, fkey, hid, act, lr, wd, epochs in step4_configs:
        X_all, midx = feat_sets[fkey]
        X_tr_a = make_aug(X_all, midx, is_tr)
        X_va = X_all[is_val]
        m = FastMLP(X_all.shape[1], hid, act, seed=42)
        res = m.fit(
            X_tr_a, y_tr_aug, X_va, y_val_all,
            epochs=epochs, batch_size=256, lr=lr, wd=wd, seed=42,
            val_mask_08=val_mask_08,
        )
        res["label"] = label
        res["features"] = fkey
        res["arch"] = list(hid)
        res["act"] = act
        results["step4_features"].append(res)
        m08, ma = res["val_0_8"], res["val_all"]
        print(
            f"{label:28s} | {res['params']:6d} | {m08['bce']:7.4f} | {m08['mse']:7.4f} | {100*m08['sign_err']:6.2f}% | "
            f"{ma['bce']:7.4f} | {ma['mse']:7.4f} | {100*ma['sign_err']:6.2f}% | {res['best_epoch']:2d} | {res['wall_s']:4.1f}",
            flush=True,
        )
        if label in ("v4_84 -> 64 -> 1 screlu", "nnue_96 -> 128 -> 1 screlu", "comb_180 -> 128 -> 1 screlu"):
            saved_models[label] = (m, fkey, midx)

    # Check mirror TTA (test-time mirror averaging) on the 3 saved models
    print("\n--- Test-Time Mirror Averaging (TTA) check ---", flush=True)
    for label, (m, fkey, midx) in saved_models.items():
        X_all, _ = feat_sets[fkey]
        X_va = X_all[is_val]
        p1 = m.predict(X_va)
        p2 = m.predict(X_va[:, midx])
        p_tta = 0.5 * (p1 + p2)
        m1_08 = compute_metrics(p1[val_mask_08], y_val_all[val_mask_08])
        mt_08 = compute_metrics(p_tta[val_mask_08], y_val_all[val_mask_08])
        m1_all = compute_metrics(p1, y_val_all)
        mt_all = compute_metrics(p_tta, y_val_all)
        results["tta_check"][label] = {
            "single_0_8": m1_08, "tta_0_8": mt_08,
            "single_all": m1_all, "tta_all": mt_all,
        }
        print(
            f"  {label:28s}: 0-8 BCE {m1_08['bce']:.4f}->{mt_08['bce']:.4f} | All BCE {m1_all['bce']:.4f}->{mt_all['bce']:.4f}",
            flush=True,
        )

    # ---------- STEP 5: Training target probe (on d6-labeled subset & full) ----------
    print("\n=== Step 5: Training target probe (evaluated vs BOTH outcome and d6 on val plies 0-8!) ===", flush=True)
    has_d6 = np.isfinite(d6)
    tr_d6_mask = is_tr & has_d6
    va_d6_08 = is_val & has_d6 & (ply <= 8)
    print(f"  Train with d6: {np.sum(tr_d6_mask)} (plies 0-8: {np.sum(tr_d6_mask & (ply<=8))}), Val plies 0-8 with d6: {np.sum(va_d6_08)}", flush=True)

    # Build ply-weighted full-train array (weight=4 for ply<=8, weight=1 for ply>8)
    w_ply_tr = np.where(ply_tr_aug <= 8, 4.0, 1.0).astype(np.float32)

    for arch_label, fkey, hid, act, lr, wd in [
        ("v4_84->64->1 screlu", "v4_84", (64,), "screlu", 3e-3, 1e-3),
        ("nnue_96->128->1 screlu", "nnue_96", (128,), "screlu", 2.5e-3, 2e-3),
        ("comb_180->128->1 screlu", "comb_180", (128,), "screlu", 2e-3, 3e-3),
    ]:
        X_all, midx = feat_sets[fkey]
        X_va_08 = X_all[va_d6_08]
        y_va_out_08 = outcome[va_d6_08]
        y_va_d6_08 = d6[va_d6_08]

        # Compare targets on the EXACT same tr_d6_mask subset (fair apples-to-apples!)
        X_tr_sub = make_aug(X_all, midx, tr_d6_mask)
        y_sub_out = np.concatenate([outcome[tr_d6_mask], outcome[tr_d6_mask]])
        y_sub_d3 = np.concatenate([d3[tr_d6_mask], d3[tr_d6_mask]])
        y_sub_d6 = np.concatenate([d6[tr_d6_mask], d6[tr_d6_mask]])
        y_sub_blend = 0.5 * y_sub_out + 0.5 * y_sub_d6

        # Also full-train outcome vs ply-weighted full-train outcome
        X_tr_full = make_aug(X_all, midx, is_tr)

        print(f"\n  [{arch_label}]", flush=True)
        print(f"  {'Target':22s} | {'vs out BCE':>10s} | {'vs out MSE':>10s} | {'out Err':>7s} | {'vs d6 BCE':>9s} | {'vs d6 MSE':>9s}", flush=True)
        runs = [
            ("outcome (d6-sub)", X_tr_sub, y_sub_out, None, 25),
            ("d3_val  (d6-sub)", X_tr_sub, y_sub_d3, None, 25),
            ("d6_val  (d6-sub)", X_tr_sub, y_sub_d6, None, 25),
            ("50/50 out+d6 (sub)", X_tr_sub, y_sub_blend, None, 25),
            ("outcome (FULL)", X_tr_full, y_tr_aug, None, 25),
            ("outcome (FULL,4x p0-8)", X_tr_full, y_tr_aug, w_ply_tr, 25),
        ]
        for tname, Xtr_u, ytr_u, sw_u, ep_u in runs:
            m = FastMLP(X_all.shape[1], hid, act, seed=42)
            m.fit(
                Xtr_u, ytr_u, X_va_08, y_va_out_08,
                sample_w=sw_u, epochs=ep_u, batch_size=256, lr=lr, wd=wd, seed=42,
            )
            p08 = m.predict(X_va_08)
            mo = compute_metrics(p08, y_va_out_08)
            md = compute_metrics(p08, y_va_d6_08)
            results["step5_targets"].append({
                "arch": arch_label,
                "target": tname,
                "vs_outcome": mo,
                "vs_d6": md,
            })
            print(
                f"  {tname:22s} | {mo['bce']:10.4f} | {mo['mse']:10.4f} | {100*mo['sign_err']:6.2f}% | {md['bce']:9.4f} | {md['mse']:9.4f}",
                flush=True,
            )

    (OUT_DIR / "step3_4_5_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved step3_4_5_results.json to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
