"""Module B prototype: thermal virtual sensor (GRU) vs linear baseline.
Usage: python thermal.py --csv data/emt/measures_v2.csv --out outputs/thermal
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from common import Standardizer, get_device, save_json, set_seed

BASE_INPUTS = ["u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient"]
TARGETS = ["pm", "stator_winding", "stator_tooth", "stator_yoke"]
EWM_SPANS = (1320, 3360, 6360, 9480)  # samples at 2 Hz; tune on validation profiles


def add_features(df: pd.DataFrame, use_torque: bool) -> tuple[pd.DataFrame, list[str]]:
    """Compute physical electrical/mechanical features from drive signals."""
    df = df.copy()
    df["i_s"] = np.sqrt(df.i_d**2 + df.i_q**2)
    df["u_s"] = np.sqrt(df.u_d**2 + df.u_q**2)
    df["p_el"] = df.u_d * df.i_d + df.u_q * df.i_q
    df["i_s_w"] = df.i_s * df.motor_speed
    cols = BASE_INPUTS + ["i_s", "u_s", "p_el", "i_s_w"] + (["torque"] if use_torque else [])
    return df, cols


def ewm_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """EWMAs per profile = 'thermal memory' for the linear baseline."""
    parts = [df[cols].to_numpy()]
    g = df.groupby("profile_id", sort=False)[cols]
    for s in EWM_SPANS:
        ewm_df = g.ewm(span=s, adjust=False).mean().reset_index(level=0, drop=True).reindex(df.index)
        parts.append(ewm_df.to_numpy())
    return np.concatenate(parts, axis=1)


def split_profiles(
    profiles, test_ids: list[int], n_val: int, seed: int
) -> tuple[list[int], list[int], list[int]]:
    """Split whole drive cycles by profile_id (never by row)."""
    profiles = sorted(int(p) for p in profiles)
    test = [int(p) for p in test_ids if int(p) in profiles]
    if len(test) < len(test_ids):
        rest = [p for p in profiles if p not in test]
        extra = np.random.default_rng(seed).choice(rest, len(test_ids) - len(test), replace=False)
        test += [int(x) for x in extra]
    rest = [p for p in profiles if p not in test]
    val = [int(v) for v in np.random.default_rng(seed + 1).choice(rest, n_val, replace=False)]
    train = [int(p) for p in rest if p not in val]
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    return train, val, test


class ThermalGRU(nn.Module):
    """GRU: its hidden state is the learned thermal memory of the motor."""

    def __init__(self, n_in: int, n_out: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        y, h = self.gru(x, h)
        return self.head(y), h


def make_chunks(seqs: list[tuple[np.ndarray, np.ndarray]], length: int, n: int, rng: np.random.Generator):
    """Random training chunks for truncated backpropagation through time."""
    xs, ys = [], []
    for _ in range(n):
        X, Y = seqs[rng.integers(len(seqs))]
        s = 0 if len(X) <= length else rng.integers(0, len(X) - length)
        x, y = X[s : s + length], Y[s : s + length]
        if len(x) < length:
            pad = length - len(x)
            x = np.vstack([x, np.repeat(x[-1:], pad, 0)])
            y = np.vstack([y, np.repeat(y[-1:], pad, 0)])
        xs.append(x)
        ys.append(y)
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(ys), dtype=torch.float32)


@torch.no_grad()
def predict_profile(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    """Run a whole profile from its start, carrying the hidden state (as it would run live)."""
    model.eval()
    y, _ = model(torch.tensor(X[None], dtype=torch.float32, device=device))
    return y[0].cpu().numpy()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute MAE (C) and largest underestimate in the hottest 10% per target."""
    out = {}
    for j, t in enumerate(TARGETS):
        err = y_pred[:, j] - y_true[:, j]
        hot = y_true[:, j] >= np.quantile(y_true[:, j], 0.9)
        out[t] = {
            "MAE_C": float(np.abs(err).mean()),
            "max_underestimate_hot10pct_C": float(max(0.0, -err[hot].min())),
        }
    out["mean_MAE_C"] = float(np.mean([out[t]["MAE_C"] for t in TARGETS]))
    return out


def run_first_epoch_loss(
    seqs: list[tuple[np.ndarray, np.ndarray]],
    n_in: int,
    n_out: int,
    seed: int = 42,
    steps: int = 10,
    chunk: int = 256,
    burn_in: int = 32,
    batch: int = 8,
    hidden: int = 64,
    lr: float = 2e-3,
) -> float:
    """Helper used by checks.py to verify CPU seed reproducibility."""
    set_seed(seed)
    device = torch.device("cpu")
    model = ThermalGRU(n_in, n_out, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    model.train()
    tot = 0.0
    for _ in range(steps):
        xb, yb = (t.to(device) for t in make_chunks(seqs, chunk, batch, rng))
        pred, _ = model(xb)
        loss = (pred[:, burn_in:] - yb[:, burn_in:]).abs().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/emt/measures_v2.csv")
    ap.add_argument("--out", default="outputs/thermal")
    ap.add_argument("--test-profiles", type=int, nargs="+", default=[60, 62, 74])
    ap.add_argument("--n-val", type=int, default=3)
    ap.add_argument("--use-torque", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--burn-in", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = get_device()
    if device.type == "cpu":
        torch.set_num_threads(2)

    raw_df = pd.read_csv(a.csv)
    print(f"Loaded {a.csv}: {len(raw_df):,} rows, columns={list(raw_df.columns)}")
    missing_cols = set(BASE_INPUTS + TARGETS + ["profile_id"] + (["torque"] if a.use_torque else [])) - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns in {a.csv}: {sorted(missing_cols)}")

    df, cols = add_features(raw_df, a.use_torque)
    assert not (set(cols) & set(TARGETS)), "Target leakage detected in input columns!"
    train_p, val_p, test_p = split_profiles(df.profile_id.unique(), a.test_profiles, a.n_val, a.seed)
    print(f"profiles count={df.profile_id.nunique()} | train={len(train_p)} ({train_p[:5]}...) | val={val_p} | test={test_p}")

    is_tr = df.profile_id.isin(train_p).to_numpy()
    is_va = df.profile_id.isin(val_p).to_numpy()
    is_te = df.profile_id.isin(test_p).to_numpy()

    # Baseline: Ridge on EWMA features (alpha tuned on validation profiles)
    E = ewm_matrix(df, cols)
    xs_b = Standardizer().fit(E[is_tr])
    X_tr_b = xs_b.transform(E[is_tr])
    y_tr_b = df.loc[is_tr, TARGETS].to_numpy()
    X_va_b = xs_b.transform(E[is_va])
    y_va_b = df.loc[is_va, TARGETS].to_numpy()

    best_alpha, best_ridge, best_va_mae = 1.0, None, 1e9
    for alpha in (0.1, 1.0, 10.0, 100.0):
        cand = Ridge(alpha=alpha).fit(X_tr_b, y_tr_b)
        va_m = metrics(y_va_b, cand.predict(X_va_b))["mean_MAE_C"]
        if va_m < best_va_mae:
            best_va_mae, best_alpha, best_ridge = va_m, alpha, cand
    ridge = best_ridge
    base_m = metrics(df.loc[is_te, TARGETS].to_numpy(), ridge.predict(xs_b.transform(E[is_te])))
    print(f"Baseline (Ridge alpha={best_alpha}) val mean MAE = {best_va_mae:.2f} C | test mean MAE = {base_m['mean_MAE_C']:.2f} C")
    for t in TARGETS:
        print(f"  [Baseline] {t:15s}: MAE = {base_m[t]['MAE_C']:.2f} C | hot10% max underest = {base_m[t]['max_underestimate_hot10pct_C']:.2f} C")

    # GRU
    xs = Standardizer().fit(df.loc[is_tr, cols].to_numpy())
    ys = Standardizer().fit(df.loc[is_tr, TARGETS].to_numpy())
    seqs = lambda ids: [
        (
            xs.transform(df[df.profile_id == p][cols].to_numpy()),
            ys.transform(df[df.profile_id == p][TARGETS].to_numpy()),
        )
        for p in ids
    ]
    tr, va = seqs(train_p), seqs(val_p)
    set_seed(a.seed)
    model = ThermalGRU(len(cols), len(TARGETS), hidden=a.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    rng = np.random.default_rng(a.seed)
    best, best_state, patience = 1e9, None, 0
    history = []

    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for _ in range(a.steps_per_epoch):
            xb, yb = (t.to(device) for t in make_chunks(tr, a.chunk, a.batch, rng))
            pred, _ = model(xb)
            loss = (pred[:, a.burn_in :] - yb[:, a.burn_in :]).abs().mean()  # MAE loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        val_mae = float(
            np.mean([np.abs(ys.inverse(predict_profile(model, X, device)) - ys.inverse(Y)).mean() for X, Y in va])
        )
        train_loss = tot / a.steps_per_epoch
        history.append({"epoch": ep + 1, "train_loss": train_loss, "val_MAE_C": val_mae})
        print(f"epoch {ep+1:3d} train_loss {train_loss:.4f} val_MAE {val_mae:.2f} C", flush=True)
        if val_mae < best:
            best, patience = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 6:
                print("early stopping")
                break
    model.load_state_dict(best_state)

    rows, preds, trues = [], [], []
    per_profile_metrics = {}
    for p in test_p:
        d = df[df.profile_id == p]
        yp = ys.inverse(predict_profile(model, xs.transform(d[cols].to_numpy()), device))
        bp = ridge.predict(xs_b.transform(E[(df.profile_id == p).to_numpy()]))
        y_true_p = d[TARGETS].to_numpy()
        preds.append(yp)
        trues.append(y_true_p)
        per_profile_metrics[str(p)] = {
            "gru": metrics(y_true_p, yp),
            "baseline_ridge_ewma": metrics(y_true_p, bp),
            "n_samples": int(len(d)),
            "duration_s": float(len(d) / 2.0),
        }
        f = pd.DataFrame({"profile_id": p, "t_s": np.arange(len(d)) / 2.0})
        for j, t in enumerate(TARGETS):
            f[f"{t}_true"] = y_true_p[:, j]
            f[f"{t}_gru"] = yp[:, j]
            f[f"{t}_baseline"] = bp[:, j]
        rows.append(f)

    gru_m = metrics(np.vstack(trues), np.vstack(preds))
    print(f"\nGRU test mean MAE = {gru_m['mean_MAE_C']:.2f} C (vs Baseline {base_m['mean_MAE_C']:.2f} C)")
    for t in TARGETS:
        print(
            f"  [GRU vs Base] {t:15s}: GRU {gru_m[t]['MAE_C']:.2f} C vs Base {base_m[t]['MAE_C']:.2f} C "
            f"| hot10% max underest GRU {gru_m[t]['max_underestimate_hot10pct_C']:.2f} C vs Base {base_m[t]['max_underestimate_hot10pct_C']:.2f} C"
        )

    pd.concat(rows).to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(a.out, "thermal_gru.pt"))
    save_json(
        {
            "split": {"train": [int(p) for p in train_p], "val": val_p, "test": test_p},
            "inputs": cols,
            "targets": TARGETS,
            "ridge_alpha": best_alpha,
            "baseline_ridge_ewma": base_m,
            "gru": gru_m,
            "per_test_profile": per_profile_metrics,
            "history": history,
            "x_scaler": xs.state(),
            "y_scaler": ys.state(),
            "args": vars(a),
        },
        os.path.join(a.out, "results.json"),
    )


if __name__ == "__main__":
    main()
