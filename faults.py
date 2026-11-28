"""Module D prototype: PMSM stator-fault diagnosis (1D CNN multi-task vs Random Forest).
Usage:
  python faults.py --inspect data/kaist_pmsm/1000W_0_00_current_interturn.tdms
  python faults.py --config config.yaml --out outputs/faults
"""
import argparse
import os
import re
from glob import glob

import numpy as np
import scipy.signal
import scipy.stats
import torch
import torch.nn as nn
import yaml
from nptdms import TdmsFile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from common import get_device, save_json, set_seed

CLASSES = ["healthy", "interturn", "intercoil"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
# Note: KAIST PMSM v5 uses underscore for most severities (e.g. 2_26) and dot for 1.01 (1000W_1.01_current_intercoil.tdms)
FNAME_RE = re.compile(r"(\d+)W_(\d+)[_.](\d+)_current_(interturn|intercoil)", re.IGNORECASE)


def parse_filename(path_or_name: str) -> dict:
    """Parse motor power (W), fault severity (%), and class from KAIST PMSM filename."""
    base = os.path.basename(path_or_name)
    m = FNAME_RE.search(base)
    if not m:
        raise ValueError(f"Filename does not match KAIST current pattern: {base}")
    power_w = int(m.group(1))
    sev_pct = float(f"{m.group(2)}.{m.group(3)}")
    family = m.group(4).lower()
    label = "healthy" if sev_pct == 0.0 else family
    return {
        "filename": base,
        "power_w": power_w,
        "severity_pct": sev_pct,
        "fault_family": family,
        "label": label,
        "class_idx": CLASS_TO_IDX[label],
    }


def inspect_tdms(path: str) -> None:
    """Inspect a TDMS file and print groups, channels, lengths, wf_increment, fs, and duration."""
    tdms = TdmsFile.read(path)
    print(f"=== Inspecting TDMS: {path} ===")
    if tdms.properties:
        print(f"Root properties: {dict(tdms.properties)}")
    found_fs = None
    ch_names = []
    for grp in tdms.groups():
        print(f"Group '{grp.name}':")
        for ch in grp.channels():
            n = len(ch)
            props = dict(ch.properties)
            wf_inc = props.get("wf_increment", None)
            fs = (1.0 / float(wf_inc)) if (wf_inc is not None and float(wf_inc) > 0) else None
            dur = (n / fs) if fs else None
            if fs and found_fs is None:
                found_fs = fs
            ch_spec = f"{grp.name}/{ch.name}"
            ch_names.append(ch_spec)
            fs_str = f"{fs:.1f} Hz" if fs else "unknown (no wf_increment)"
            dur_str = f"{dur:.3f} s" if dur is not None else "unknown"
            print(f"  Channel '{ch.name}' (spec: '{ch_spec}'): samples={n:,}, dtype={ch.dtype}, fs={fs_str}, duration={dur_str}")
            if props:
                print(f"    properties: {props}")

    print("\n--- Sample Label Parsing Check (5 filenames) ---")
    sample_names = [
        "1000W_0_00_current_interturn.tdms",
        "1000W_0_00_current_intercoil.tdms",
        "1000W_2_26_current_interturn.tdms",
        "1000W_5_65_current_intercoil.tdms",
        "1500W_11_30_current_interturn.tdms",
    ]
    for fn in sample_names:
        info = parse_filename(fn)
        print(f"  {fn:38s} -> power={info['power_w']}W, class={info['label']:9s}, severity={info['severity_pct']:.2f}%")


def load_tdms_currents(path: str, channel_specs: list[str], fallback_fs: float) -> tuple[np.ndarray, float]:
    """Load 3-phase current channels from a TDMS file as float32 [3, N] and return (signal, fs_hz)."""
    if any("<from --inspect>" in c for c in channel_specs) or len(channel_specs) != 3:
        raise ValueError(
            f"Invalid current_channels={channel_specs} in config.yaml. Run `python faults.py --inspect <file>` first."
        )
    tdms = TdmsFile.read(path)
    all_channels = {}
    for grp in tdms.groups():
        for ch in grp.channels():
            all_channels[f"{grp.name}/{ch.name}"] = ch
            if ch.name not in all_channels:
                all_channels[ch.name] = ch

    arrays = []
    fs_detected = None
    for spec in channel_specs:
        if spec not in all_channels:
            raise KeyError(
                f"Channel '{spec}' not found in {path}. Available channels: {list(all_channels.keys())}"
            )
        ch = all_channels[spec]
        arrays.append(np.asarray(ch[:], dtype=np.float32))
        wf_inc = ch.properties.get("wf_increment", None)
        if wf_inc is not None and float(wf_inc) > 0 and fs_detected is None:
            fs_detected = 1.0 / float(wf_inc)

    min_len = min(len(a) for a in arrays)
    sig = np.stack([a[:min_len] for a in arrays], axis=0)
    return sig, float(fs_detected if fs_detected is not None else fallback_fs)


def decimate_signal(sig: np.ndarray, fs_in: float, fs_out: float) -> tuple[np.ndarray, float]:
    """Anti-alias FIR filter and zero-phase decimate per phase from fs_in to fs_out."""
    q = int(round(fs_in / fs_out))
    if q <= 1:
        return sig.astype(np.float32), float(fs_in)
    # Decimate per phase in float64 for filter numerical stability
    out = scipy.signal.decimate(sig.astype(np.float64), q, ftype="fir", zero_phase=True, axis=-1)
    return out.astype(np.float32), float(fs_in / q)


def normalize_window(win: np.ndarray) -> np.ndarray:
    """Divide all three phases by the mean RMS of the three phases in this window."""
    phase_rms = np.sqrt(np.mean(win**2, axis=-1))
    mean_rms = float(np.mean(phase_rms)) + 1e-8
    return (win / mean_rms).astype(np.float32)


def extract_windows_in_range(sig: np.ndarray, start: int, end: int, window: int, stride: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Slice windows completely within [start, end) without crossing boundaries."""
    wins = []
    bounds = []
    for s in range(start, end - window + 1, stride):
        e = s + window
        assert e <= end
        wins.append(normalize_window(sig[:, s:e]))
        bounds.append((s, e - 1))  # inclusive sample indices [s, e-1]
    if not wins:
        return np.empty((0, sig.shape[0], window), dtype=np.float32), []
    return np.stack(wins, axis=0), bounds


def split_and_window_recording(sig: np.ndarray, window: int = 2048, train_overlap: float = 0.5) -> dict:
    """Time-block split: 70% train, 15% val, 15% test with 1-window gaps between blocks."""
    n_samples = sig.shape[-1]
    usable = n_samples - 2 * window
    if usable < 3 * window:
        raise ValueError(f"Recording too short ({n_samples} samples) for window={window} with 2 gaps.")

    tr_start = 0
    tr_end = int(0.70 * usable)
    va_start = tr_end + window
    va_end = va_start + int(0.15 * usable)
    te_start = va_end + window
    te_end = n_samples

    tr_stride = max(1, int(round(window * (1.0 - train_overlap))))
    X_tr, b_tr = extract_windows_in_range(sig, tr_start, tr_end, window, tr_stride)
    X_va, b_va = extract_windows_in_range(sig, va_start, va_end, window, window)
    X_te, b_te = extract_windows_in_range(sig, te_start, te_end, window, window)

    assert len(b_tr) > 0 and len(b_va) > 0 and len(b_te) > 0, "Empty split encountered!"
    max_tr = max(e for _, e in b_tr)
    min_va, max_va = min(s for s, _ in b_va), max(e for _, e in b_va)
    min_te, max_te = min(s for s, _ in b_te), max(e for _, e in b_te)
    assert max_tr < min_va and max_va < min_te, "Window leakage across time-block boundaries!"

    return {
        "train": X_tr,
        "val": X_va,
        "test": X_te,
        "bounds": {
            "n_samples": int(n_samples),
            "train_sample_range": [int(b_tr[0][0]), int(max_tr)],
            "val_sample_range": [int(min_va), int(max_va)],
            "test_sample_range": [int(min_te), int(max_te)],
        },
    }


def symmetrical_components_ratio(win: np.ndarray, fs: float) -> float:
    """Compute |I2| / |I1| at the fundamental frequency peak (< 500 Hz)."""
    n = win.shape[-1]
    fft_vals = np.fft.rfft(win, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    valid = np.where((freqs > 0.0) & (freqs < 500.0))[0]
    mag_mean = np.abs(fft_vals[:, valid]).mean(axis=0)
    k = int(valid[int(np.argmax(mag_mean))])
    Ia, Ib, Ic = fft_vals[0, k], fft_vals[1, k], fft_vals[2, k]
    a = np.exp(1j * 2.0 * np.pi / 3.0)
    I1 = (Ia + a * Ib + (a**2) * Ic) / 3.0
    I2 = (Ia + (a**2) * Ib + a * Ic) / 3.0
    return float(np.abs(I2) / (np.abs(I1) + 1e-8))


def extract_rf_features(windows: np.ndarray, fs: float, chunk_size: int = 1024) -> np.ndarray:
    """Extract EEE time/frequency features + negative-sequence ratio per window (vectorized).
    Per window (3 phases):
      - Per phase: RMS, kurtosis, crest factor (3 * 3 = 9)
      - 16 log-spaced FFT magnitude bands (10 Hz - 5 kHz) per phase (16 * 3 = 48)
      - Symmetrical component ratio |I2|/|I1| (1)
      Total = 58 features per window.
    """
    n_win, n_ch, n_t = windows.shape
    freqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    band_edges = np.geomspace(10.0, min(5000.0, fs / 2.0), 17)
    band_masks = []
    for i in range(16):
        lo, hi = band_edges[i], band_edges[i + 1]
        mask = (freqs >= lo) & (freqs <= hi if i == 15 else freqs < hi)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (lo + hi))))
            mask = np.zeros_like(freqs, dtype=bool)
            mask[nearest] = True
        band_masks.append(mask)

    valid_f = np.where((freqs > 0.0) & (freqs < 500.0))[0]
    a_seq = np.exp(1j * 2.0 * np.pi / 3.0)
    feats = np.zeros((n_win, n_ch * 3 + n_ch * 16 + 1), dtype=np.float32)

    for s in range(0, n_win, chunk_size):
        w = windows[s : s + chunk_size]  # [B, 3, T]
        b_len = len(w)
        rms = np.sqrt(np.mean(w**2, axis=-1))  # [B, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            kurt = scipy.stats.kurtosis(w, axis=-1, fisher=True)
        kurt = np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0)
        crest = np.max(np.abs(w), axis=-1) / (rms + 1e-8)

        fft_vals = np.fft.rfft(w, axis=-1)  # [B, 3, F]
        mag = np.abs(fft_vals)

        col = 0
        for p in range(n_ch):
            feats[s : s + b_len, col] = rms[:, p]
            feats[s : s + b_len, col + 1] = kurt[:, p]
            feats[s : s + b_len, col + 2] = crest[:, p]
            col += 3
        for p in range(n_ch):
            for b_mask in band_masks:
                feats[s : s + b_len, col] = mag[:, p, b_mask].sum(axis=-1)
                col += 1

        mag_mean = mag[:, :, valid_f].mean(axis=1)  # [B, len(valid_f)]
        k_idx = valid_f[np.argmax(mag_mean, axis=-1)]
        row_idx = np.arange(b_len)
        Ia = fft_vals[row_idx, 0, k_idx]
        Ib = fft_vals[row_idx, 1, k_idx]
        Ic = fft_vals[row_idx, 2, k_idx]
        I1 = (Ia + a_seq * Ib + (a_seq**2) * Ic) / 3.0
        I2 = (Ia + (a_seq**2) * Ib + a_seq * Ic) / 3.0
        feats[s : s + b_len, col] = np.abs(I2) / (np.abs(I1) + 1e-8)

    return feats


class CurrentWindowDataset(Dataset):
    """Dataset of 3-phase current windows with optional training-only physical augmentations."""

    def __init__(self, X: np.ndarray, y_cls: np.ndarray, y_sev: np.ndarray, augment: bool = False, seed: int = 42):
        self.X = X.astype(np.float32)
        self.y_cls = y_cls.astype(np.int64)
        self.y_sev = y_sev.astype(np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx].copy()  # [3, T]
        if self.augment:
            # 1. Cyclic phase rotation: (a,b,c) -> (b,c,a) or (c,a,b) preserves sequence order
            rot = int(self.rng.integers(0, 3))
            if rot > 0:
                x = np.roll(x, shift=-rot, axis=0)
            # 2. Random circular time shift
            shift = int(self.rng.integers(0, x.shape[-1]))
            if shift > 0:
                x = np.roll(x, shift=shift, axis=-1)
            # 3. Random gain 0.9 - 1.1
            gain = float(self.rng.uniform(0.9, 1.1))
            x = x * gain
            # 4. Gaussian noise (1% of RMS)
            rms = float(np.sqrt(np.mean(x**2))) + 1e-8
            x = x + self.rng.normal(0.0, 0.01 * rms, size=x.shape).astype(np.float32)
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(self.y_cls[idx], dtype=torch.long),
            torch.tensor(self.y_sev[idx], dtype=torch.float32),
        )


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, s: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride=s, padding=k // 2),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FaultCNN(nn.Module):
    """1D CNN on 3-phase current windows, two heads (multi-task):
       - classification: healthy / inter-turn / inter-coil
       - regression: fault severity in % (0 for healthy)."""

    def __init__(self, n_ch: int = 3, n_cls: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(n_ch, 32, 64, s=4),  # wide first kernel acts as a learned band-pass filter
            ConvBlock(32, 64, 9),
            ConvBlock(64, 128, 5),
            ConvBlock(128, 128, 3),        # <- Grad-CAM target layer
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(128, n_cls)
        self.sev_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.pool(self.features(x)).squeeze(-1)
        f = self.drop(f)
        return self.cls_head(f), self.sev_head(f).squeeze(-1)


def multitask_loss(
    logits: torch.Tensor,
    sev_pred: torch.Tensor,
    y_cls: torch.Tensor,
    y_sev: torch.Tensor,
    class_weights: torch.Tensor,
    lam: float = 0.5,
) -> torch.Tensor:
    ce = nn.functional.cross_entropy(logits, y_cls, weight=class_weights)
    mse = nn.functional.mse_loss(sev_pred, y_sev / 10.0)  # severity scaled to ~0-1
    return ce + lam * mse


def compute_class_weights(y_cls: np.ndarray, n_cls: int = 3) -> np.ndarray:
    """Inverse class frequency weights normalized to mean 1.0."""
    counts = np.bincount(y_cls, minlength=n_cls).astype(np.float64)
    inv = 1.0 / np.maximum(counts, 1.0)
    inv = inv / inv.mean()
    return inv.astype(np.float32)


def run_first_epoch_cnn_loss(
    X: np.ndarray, y_cls: np.ndarray, y_sev: np.ndarray, seed: int = 42, batch_size: int = 32
) -> float:
    """Helper used by checks.py to verify CPU seed reproducibility."""
    set_seed(seed)
    device = torch.device("cpu")
    ds = CurrentWindowDataset(X, y_cls, y_sev, augment=True, seed=seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    model = FaultCNN().to(device)
    cw = torch.tensor(compute_class_weights(y_cls), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    tot, n_b = 0.0, 0
    for xb, yb_c, yb_s in loader:
        xb, yb_c, yb_s = xb.to(device), yb_c.to(device), yb_s.to(device)
        logits, sev_p = model(xb)
        loss = multitask_loss(logits, sev_p, yb_c, yb_s, cw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        n_b += 1
    return tot / max(n_b, 1)


@torch.no_grad()
def predict_cnn(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 128):
    """Return (probs [N, 3], pred_cls [N], pred_sev_pct [N])."""
    model.eval()
    probs_list, sev_list = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
        logits, sev_scaled = model(xb)
        probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
        sev_list.append((sev_scaled * 10.0).cpu().numpy())
    probs = np.vstack(probs_list)
    preds = np.argmax(probs, axis=-1)
    sev_pct = np.clip(np.concatenate(sev_list), 0.0, None)
    return probs, preds, sev_pct


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_cls = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {CLASSES[i]: float(per_cls[i]) for i in range(len(CLASSES))},
        "confusion_matrix": cm.astype(int).tolist(),
    }


def severity_metrics(y_true_cls: np.ndarray, y_true_sev: np.ndarray, y_pred_sev: np.ndarray) -> dict:
    faulty = y_true_cls != CLASS_TO_IDX["healthy"]
    all_mae = float(np.abs(y_pred_sev - y_true_sev).mean())
    if np.sum(faulty) >= 2 and np.std(y_true_sev[faulty]) > 1e-8 and np.std(y_pred_sev[faulty]) > 1e-8:
        rho, pval = scipy.stats.spearmanr(y_true_sev[faulty], y_pred_sev[faulty])
        spearman = float(rho)
        spearman_p = float(pval)
    else:
        spearman, spearman_p = 0.0, 1.0
    faulty_mae = float(np.abs(y_pred_sev[faulty] - y_true_sev[faulty]).mean()) if np.any(faulty) else 0.0
    return {
        "faulty_MAE_pct": faulty_mae,
        "faulty_spearman": spearman,
        "faulty_spearman_pval": spearman_p,
        "all_windows_MAE_pct": all_mae,
        "n_faulty_windows": int(np.sum(faulty)),
    }


def count_by_class(y_cls: np.ndarray) -> dict:
    counts = np.bincount(y_cls, minlength=len(CLASSES))
    d = {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}
    d["total"] = int(len(y_cls))
    return d


def load_motor_recordings(
    data_dir: str, power_w: int, channel_specs: list[str], fallback_fs: float, target_fs: float
) -> tuple[list[dict], float]:
    """Load, de-duplicate healthy files if identical, and decimate all recordings for a given motor power."""
    tdms_files = sorted(glob(os.path.join(data_dir, "*.tdms")))
    matched = []
    for fpath in tdms_files:
        try:
            meta = parse_filename(fpath)
        except ValueError:
            continue
        if meta["power_w"] == power_w:
            matched.append((fpath, meta))

    if not matched:
        return [], target_fs

    healthy_raws = []
    recordings = []
    actual_fs = target_fs

    for fpath, meta in matched:
        raw_sig, fs_in = load_tdms_currents(fpath, channel_specs, fallback_fs)
        if meta["label"] == "healthy":
            is_dup = any(
                raw_sig.shape == prev_sig.shape and np.allclose(raw_sig, prev_sig, rtol=1e-5, atol=1e-6)
                for prev_name, prev_sig in healthy_raws
            )
            if is_dup:
                print(f"  [Dedup] Skipping identical healthy recording: {meta['filename']}")
                continue
            healthy_raws.append((meta["filename"], raw_sig))

        dec_sig, actual_fs = decimate_signal(raw_sig, fs_in, target_fs)
        recordings.append({"path": fpath, "meta": meta, "signal": dec_sig, "fs_in": fs_in, "fs": actual_fs})
        print(
            f"  Loaded {meta['filename']:38s} | class={meta['label']:9s} sev={meta['severity_pct']:5.2f}% "
            f"| {fs_in/1000:.0f}->{actual_fs/1000:.1f} kHz | samples={dec_sig.shape[-1]:,}"
        )

    return recordings, actual_fs


def select_sample_windows(
    X_te: np.ndarray,
    y_te: np.ndarray,
    sev_te: np.ndarray,
    src_te: np.ndarray,
    probs: np.ndarray,
    cnn_pred: np.ndarray,
    cnn_sev: np.ndarray,
    rf_pred: np.ndarray,
    n_total: int = 40,
    seed: int = 42,
) -> dict:
    """Select 40 balanced test windows, ensuring at least one wrong prediction is included if any exist."""
    rng = np.random.default_rng(seed)
    wrong_indices = np.where(cnn_pred != y_te)[0]
    chosen = []

    if len(wrong_indices) > 0:
        # Guarantee at least up to 3 wrong predictions are preserved in sample_windows.npz for Grad-CAM / dashboard
        n_wrong_keep = min(len(wrong_indices), 3)
        chosen.extend(rng.choice(wrong_indices, size=n_wrong_keep, replace=False).tolist())

    per_cls_target = n_total // len(CLASSES)
    for c in range(len(CLASSES)):
        cls_idx = [i for i in np.where(y_te == c)[0] if i not in chosen]
        already_c = sum(1 for i in chosen if y_te[i] == c)
        need = max(0, per_cls_target - already_c)
        if len(cls_idx) > 0 and need > 0:
            take = min(len(cls_idx), need)
            chosen.extend(rng.choice(cls_idx, size=take, replace=False).tolist())

    remaining_pool = [i for i in range(len(X_te)) if i not in chosen]
    still_need = min(len(remaining_pool), max(0, n_total - len(chosen)))
    if still_need > 0:
        chosen.extend(rng.choice(remaining_pool, size=still_need, replace=False).tolist())

    chosen = sorted(chosen)
    return {
        "windows": X_te[chosen],
        "y_true": y_te[chosen],
        "sev_true": sev_te[chosen],
        "cnn_probs": probs[chosen],
        "cnn_pred": cnn_pred[chosen],
        "cnn_sev": cnn_sev[chosen],
        "rf_pred": rf_pred[chosen],
        "test_indices": np.array(chosen, dtype=np.int64),
        "source_files": src_te[chosen],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", type=str, default=None, help="Inspect a single TDMS file and exit")
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--out", type=str, default="outputs/faults")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    a = ap.parse_args()

    if a.inspect:
        inspect_tdms(a.inspect)
        return

    with open(a.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    fcfg = cfg["faults"]
    data_dir = fcfg["dir"]
    train_power = int(fcfg.get("train_power_w", 1000))
    channel_specs = list(fcfg["current_channels"])
    fallback_fs = float(fcfg.get("fs_hz", 100000))
    target_fs = float(fcfg.get("target_fs_hz", 10000))
    window = int(fcfg.get("window", 2048))
    train_overlap = float(fcfg.get("train_overlap", 0.5))

    set_seed(seed)
    os.makedirs(a.out, exist_ok=True)
    device = get_device()

    print(f"Loading {train_power}W recordings from {data_dir} ...")
    recordings, fs = load_motor_recordings(data_dir, train_power, channel_specs, fallback_fs, target_fs)
    if not recordings:
        raise FileNotFoundError(f"No {train_power}W current .tdms files found in {data_dir}")

    splits_X = {"train": [], "val": [], "test": []}
    splits_y = {"train": [], "val": [], "test": []}
    splits_sev = {"train": [], "val": [], "test": []}
    splits_src = {"train": [], "val": [], "test": []}
    recording_splits_log = []

    for rec in recordings:
        meta = rec["meta"]
        sw = split_and_window_recording(rec["signal"], window=window, train_overlap=train_overlap)
        for sp in ("train", "val", "test"):
            n_w = len(sw[sp])
            splits_X[sp].append(sw[sp])
            splits_y[sp].append(np.full(n_w, meta["class_idx"], dtype=np.int64))
            splits_sev[sp].append(np.full(n_w, meta["severity_pct"], dtype=np.float32))
            splits_src[sp].append(np.full(n_w, meta["filename"], dtype=object))
        recording_splits_log.append(
            {
                "filename": meta["filename"],
                "power_w": meta["power_w"],
                "label": meta["label"],
                "severity_pct": meta["severity_pct"],
                "n_train": int(len(sw["train"])),
                "n_val": int(len(sw["val"])),
                "n_test": int(len(sw["test"])),
                **sw["bounds"],
            }
        )

    X_tr, y_tr, sev_tr = np.concatenate(splits_X["train"]), np.concatenate(splits_y["train"]), np.concatenate(splits_sev["train"])
    X_va, y_va, sev_va = np.concatenate(splits_X["val"]), np.concatenate(splits_y["val"]), np.concatenate(splits_sev["val"])
    X_te, y_te, sev_te = np.concatenate(splits_X["test"]), np.concatenate(splits_y["test"]), np.concatenate(splits_sev["test"])
    src_te = np.concatenate(splits_src["test"])

    window_counts = {
        "train": count_by_class(y_tr),
        "val": count_by_class(y_va),
        "test": count_by_class(y_te),
    }
    print("\nWindow counts per split:")
    for sp, wc in window_counts.items():
        print(f"  {sp:5s}: {wc}")

    # --- Baseline: EEE features + Random Forest ---
    print("\nExtracting EEE + symmetrical-component features for Random Forest baseline...")
    F_tr = extract_rf_features(X_tr, fs)
    F_va = extract_rf_features(X_va, fs)
    F_te = extract_rf_features(X_te, fs)

    # Quick physics sanity print on |I2|/|I1| across classes
    for c_idx, c_name in enumerate(CLASSES):
        mask_c = y_tr == c_idx
        if np.any(mask_c):
            print(f"  Mean train |I2|/|I1| ({c_name:9s}): {F_tr[mask_c, -1].mean():.4f}")

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    rf.fit(F_tr, y_tr)
    rf_va_pred = rf.predict(F_va)
    rf_te_pred = rf.predict(F_te)
    rf_metrics = classification_metrics(y_te, rf_te_pred)
    print(f"\n[RF Baseline] val macro-F1 = {f1_score(y_va, rf_va_pred, average='macro'):.4f} | test macro-F1 = {rf_metrics['macro_f1']:.4f} | acc = {rf_metrics['accuracy']:.4f}")
    print(f"[RF Baseline] Confusion matrix (rows=true, cols=pred {CLASSES}):\n{np.array(rf_metrics['confusion_matrix'])}")

    # --- Deep Model: Multi-task 1D CNN ---
    print("\nTraining Multi-task 1D CNN...")
    set_seed(seed)
    train_ds = CurrentWindowDataset(X_tr, y_tr, sev_tr, augment=True, seed=seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, generator=gen)

    model = FaultCNN(n_ch=3, n_cls=len(CLASSES), dropout=0.3).to(device)
    cw_np = compute_class_weights(y_tr, len(CLASSES))
    cw_t = torch.tensor(cw_np, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    best_f1, best_val_loss, best_state, wait = -1.0, 1e9, None, 0
    history = []

    for ep in range(a.epochs):
        model.train()
        tot_loss, n_batches = 0.0, 0
        for xb, yb_c, yb_s in train_loader:
            xb, yb_c, yb_s = xb.to(device), yb_c.to(device), yb_s.to(device)
            logits, sev_p = model(xb)
            loss = multitask_loss(logits, sev_p, yb_c, yb_s, cw_t, lam=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            n_batches += 1
        sched.step()

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            xva_t = torch.tensor(X_va, dtype=torch.float32, device=device)
            yva_c_t = torch.tensor(y_va, dtype=torch.long, device=device)
            yva_s_t = torch.tensor(sev_va, dtype=torch.float32, device=device)
            va_logits, va_sev_s = model(xva_t)
            val_loss = float(multitask_loss(va_logits, va_sev_s, yva_c_t, yva_s_t, cw_t, lam=0.5).item())
            va_preds = torch.argmax(va_logits, dim=-1).cpu().numpy()
            val_f1 = float(f1_score(y_va, va_preds, labels=[0, 1, 2], average="macro", zero_division=0))

        tr_loss = tot_loss / max(n_batches, 1)
        history.append({"epoch": ep + 1, "train_loss": tr_loss, "val_loss": val_loss, "val_macro_f1": val_f1})
        print(f"epoch {ep+1:3d} train_loss={tr_loss:.4f} val_loss={val_loss:.4f} val_macro_F1={val_f1:.4f}", flush=True)

        # Early stopping on validation macro-F1 (with val_loss tie-breaker when macro-F1 saturates)
        improved = (val_f1 > best_f1 + 1e-6) or (abs(val_f1 - best_f1) <= 1e-6 and val_loss < best_val_loss - 1e-4)
        if improved:
            best_f1 = max(best_f1, val_f1)
            best_val_loss = min(best_val_loss, val_loss) if abs(val_f1 - best_f1) <= 1e-6 else val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= a.patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    probs_te, cnn_te_pred, cnn_te_sev = predict_cnn(model, X_te, device)
    cnn_cls_m = classification_metrics(y_te, cnn_te_pred)
    cnn_sev_m = severity_metrics(y_te, sev_te, cnn_te_sev)
    cnn_metrics = {**cnn_cls_m, "severity": cnn_sev_m}

    print(
        f"\n[1D CNN] test macro-F1 = {cnn_metrics['macro_f1']:.4f} (vs RF {rf_metrics['macro_f1']:.4f}) "
        f"| acc = {cnn_metrics['accuracy']:.4f}"
    )
    print(f"[1D CNN] Confusion matrix (rows=true, cols=pred {CLASSES}):\n{np.array(cnn_metrics['confusion_matrix'])}")
    print(
        f"[1D CNN] Faulty severity MAE = {cnn_sev_m['faulty_MAE_pct']:.2f}% "
        f"| Spearman rho = {cnn_sev_m['faulty_spearman']:.4f}"
    )

    # --- Optional bonus cross-motor test (1500W / 3000W if present in data_dir) ---
    cross_motor_results = {}
    cross_wrong_pack = None
    for other_power in (1500, 3000):
        if other_power == train_power:
            continue
        other_recs, _ = load_motor_recordings(data_dir, other_power, channel_specs, fallback_fs, target_fs)
        if not other_recs:
            continue
        print(f"\nRunning cross-motor evaluation on {other_power}W ({len(other_recs)} recordings)...")
        cm_X, cm_y, cm_sev, cm_src = [], [], [], []
        for rec in other_recs:
            wins, _ = extract_windows_in_range(rec["signal"], 0, rec["signal"].shape[-1], window, window)
            n_w = len(wins)
            cm_X.append(wins)
            cm_y.append(np.full(n_w, rec["meta"]["class_idx"], dtype=np.int64))
            cm_sev.append(np.full(n_w, rec["meta"]["severity_pct"], dtype=np.float32))
            cm_src.append(np.full(n_w, rec["meta"]["filename"], dtype=object))
        cm_X_all = np.concatenate(cm_X)
        cm_y_all = np.concatenate(cm_y)
        cm_sev_all = np.concatenate(cm_sev)
        cm_src_all = np.concatenate(cm_src)

        cm_rf_pred = rf.predict(extract_rf_features(cm_X_all, fs))
        cm_probs, cm_cnn_pred, cm_cnn_sev = predict_cnn(model, cm_X_all, device)
        cm_rf_m = classification_metrics(cm_y_all, cm_rf_pred)
        cm_cnn_m = {
            **classification_metrics(cm_y_all, cm_cnn_pred),
            "severity": severity_metrics(cm_y_all, cm_sev_all, cm_cnn_sev),
        }
        cross_motor_results[f"{other_power}W"] = {
            "window_counts": count_by_class(cm_y_all),
            "baseline_rf": cm_rf_m,
            "cnn": cm_cnn_m,
        }
        print(
            f"[Cross-motor {other_power}W] RF macro-F1 = {cm_rf_m['macro_f1']:.4f} | "
            f"CNN macro-F1 = {cm_cnn_m['macro_f1']:.4f} | severity Spearman = {cm_cnn_m['severity']['faulty_spearman']:.4f}"
        )
        if cross_wrong_pack is None and np.any(cm_cnn_pred != cm_y_all):
            w_idx = int(np.where(cm_cnn_pred != cm_y_all)[0][0])
            cross_wrong_pack = {
                "window": cm_X_all[w_idx],
                "y_true": int(cm_y_all[w_idx]),
                "sev_true": float(cm_sev_all[w_idx]),
                "cnn_probs": cm_probs[w_idx],
                "cnn_pred": int(cm_cnn_pred[w_idx]),
                "cnn_sev": float(cm_cnn_sev[w_idx]),
                "rf_pred": int(cm_rf_pred[w_idx]),
                "source_file": str(cm_src_all[w_idx]),
            }

    # Save 40 balanced test windows for dashboard & Grad-CAM
    samples = select_sample_windows(
        X_te, y_te, sev_te, src_te, probs_te, cnn_te_pred, cnn_te_sev, rf_te_pred, n_total=40, seed=seed
    )
    # If 1000W test set had 0 errors and cross-motor had an error, append 1 cross-motor error window (clearly tagged by source_file)
    if not np.any(samples["cnn_pred"] != samples["y_true"]) and cross_wrong_pack is not None:
        samples["windows"] = np.concatenate([samples["windows"], cross_wrong_pack["window"][None]], axis=0)
        samples["y_true"] = np.append(samples["y_true"], cross_wrong_pack["y_true"])
        samples["sev_true"] = np.append(samples["sev_true"], cross_wrong_pack["sev_true"])
        samples["cnn_probs"] = np.concatenate([samples["cnn_probs"], cross_wrong_pack["cnn_probs"][None]], axis=0)
        samples["cnn_pred"] = np.append(samples["cnn_pred"], cross_wrong_pack["cnn_pred"])
        samples["cnn_sev"] = np.append(samples["cnn_sev"], cross_wrong_pack["cnn_sev"])
        samples["rf_pred"] = np.append(samples["rf_pred"], cross_wrong_pack["rf_pred"])
        samples["test_indices"] = np.append(samples["test_indices"], -1)
        samples["source_files"] = np.append(samples["source_files"], np.array([cross_wrong_pack["source_file"]], dtype=object))

    np.savez_compressed(
        os.path.join(a.out, "sample_windows.npz"),
        windows=samples["windows"],
        y_true=samples["y_true"],
        sev_true=samples["sev_true"],
        cnn_probs=samples["cnn_probs"],
        cnn_pred=samples["cnn_pred"],
        cnn_sev=samples["cnn_sev"],
        rf_pred=samples["rf_pred"],
        test_indices=samples["test_indices"],
        source_files=np.array(samples["source_files"], dtype=str),
        classes=np.array(CLASSES, dtype=str),
        fs=np.float32(fs),
    )

    torch.save(model.state_dict(), os.path.join(a.out, "fault_cnn.pt"))
    save_json(
        {
            "classes": CLASSES,
            "train_power_w": train_power,
            "current_channels": channel_specs,
            "fs_hz": fs,
            "window": window,
            "train_overlap": train_overlap,
            "split_note": (
                "In-motor evaluation uses a 70/15/15 chronological time-block split per recording with 1-window gaps. "
                "Time-block splits within one steady-state recording are weaker than cross-recording/cross-motor splits."
            ),
            "window_counts": window_counts,
            "recording_splits": recording_splits_log,
            "class_weights": {CLASSES[i]: float(cw_np[i]) for i in range(len(CLASSES))},
            "baseline_rf": rf_metrics,
            "cnn": cnn_metrics,
            "cross_motor": cross_motor_results,
            "history": history,
            "seed": seed,
        },
        os.path.join(a.out, "results.json"),
    )


if __name__ == "__main__":
    main()
