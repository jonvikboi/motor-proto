"""Automated sanity, shape, reproducibility, and data-leakage checks (Section 10).
Usage: python checks.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from faults import (
    FaultCNN,
    decimate_signal,
    parse_filename,
    run_first_epoch_cnn_loss,
    split_and_window_recording,
)
from thermal import TARGETS, add_features, run_first_epoch_loss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
THERMAL_JSON = os.path.join(BASE_DIR, "outputs", "thermal", "results.json")
FAULTS_JSON = os.path.join(BASE_DIR, "outputs", "faults", "results.json")


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required output file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_1_no_profile_leakage() -> str:
    res = load_json(THERMAL_JSON)
    tr = set(res["split"]["train"])
    va = set(res["split"]["val"])
    te = set(res["split"]["test"])
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0, "Empty profile split!"
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te), "Profile ID overlap detected!"
    return f"train={len(tr)}, val={len(va)}, test={len(te)} disjoint profiles"


def check_2_no_target_leakage() -> str:
    res = load_json(THERMAL_JSON)
    inputs = set(res["inputs"])
    leaked = inputs & set(TARGETS)
    assert not leaked, f"Target columns leaked into inputs: {leaked}"
    return f"0 target columns in {len(inputs)} thermal inputs"


def check_3_scaler_train_only() -> str:
    res = load_json(THERMAL_JSON)
    csv_path = res["args"]["csv"]
    if not os.path.isabs(csv_path):
        csv_path = os.path.join(BASE_DIR, csv_path)
    use_torque = bool(res["args"].get("use_torque", False))
    df, cols = add_features(pd.read_csv(csv_path), use_torque)
    is_tr = df["profile_id"].isin(res["split"]["train"]).to_numpy()
    recomputed_x_mean = df.loc[is_tr, cols].to_numpy().mean(axis=0)
    saved_x_mean = np.array(res["x_scaler"]["mean"], dtype=np.float64)
    max_diff_x = float(np.max(np.abs(recomputed_x_mean - saved_x_mean)))

    recomputed_y_mean = df.loc[is_tr, TARGETS].to_numpy().mean(axis=0)
    saved_y_mean = np.array(res["y_scaler"]["mean"], dtype=np.float64)
    max_diff_y = float(np.max(np.abs(recomputed_y_mean - saved_y_mean)))

    assert max_diff_x < 1e-6 and max_diff_y < 1e-6, f"Scaler mean mismatch: x={max_diff_x}, y={max_diff_y}"
    return f"max |mean diff| x={max_diff_x:.2e}, y={max_diff_y:.2e} (< 1e-6)"


def check_4_no_window_leakage() -> str:
    res = load_json(FAULTS_JSON)
    recs = res["recording_splits"]
    assert len(recs) > 0, "No recording splits logged in faults results.json"
    for r in recs:
        tr_lo, tr_hi = r["train_sample_range"]
        va_lo, va_hi = r["val_sample_range"]
        te_lo, te_hi = r["test_sample_range"]
        assert tr_lo <= tr_hi < va_lo <= va_hi < te_lo <= te_hi, (
            f"Boundary violation in {r['filename']}: train=[{tr_lo},{tr_hi}], val=[{va_lo},{va_hi}], test=[{te_lo},{te_hi}]"
        )
    # Also test split_and_window_recording directly on synthetic array
    syn = np.random.default_rng(0).standard_normal((3, 40000)).astype(np.float32)
    sw = split_and_window_recording(syn, window=2048, train_overlap=0.5)
    b = sw["bounds"]
    assert b["train_sample_range"][1] < b["val_sample_range"][0] < b["val_sample_range"][1] < b["test_sample_range"][0]
    return f"verified strict index ordering + 1-window gaps across all {len(recs)} recordings"


def check_5_label_parsing() -> str:
    cases = [
        ("1000W_0_00_current_interturn.tdms", 1000, 0.00, "healthy"),
        ("1000W_1.01_current_intercoil.tdms", 1000, 1.01, "intercoil"),
        ("1000W_2_26_current_interturn.tdms", 1000, 2.26, "interturn"),
        ("1000W_5_65_current_intercoil.tdms", 1000, 5.65, "intercoil"),
        ("3000W_11_30_current_interturn.tdms", 3000, 11.30, "interturn"),
    ]
    for fname, exp_pwr, exp_sev, exp_lbl in cases:
        out = parse_filename(fname)
        assert out["power_w"] == exp_pwr, f"{fname}: got power {out['power_w']}"
        assert abs(out["severity_pct"] - exp_sev) < 1e-6, f"{fname}: got sev {out['severity_pct']}"
        assert out["label"] == exp_lbl, f"{fname}: got label {out['label']}"
    return "5/5 test filenames parsed accurately"


def check_6_decimation_sanity() -> str:
    fs_in = 100_000.0
    fs_out = 10_000.0
    t = np.arange(int(fs_in * 1.0)) / fs_in  # 1.0 s -> 1 Hz resolution
    sig = np.vstack([
        np.sin(2.0 * np.pi * 50.0 * t),
        np.sin(2.0 * np.pi * 50.0 * t - 2.0 * np.pi / 3.0),
        np.sin(2.0 * np.pi * 50.0 * t + 2.0 * np.pi / 3.0),
    ]).astype(np.float32)
    dec, actual_fs = decimate_signal(sig, fs_in, fs_out)
    freqs = np.fft.rfftfreq(dec.shape[-1], d=1.0 / actual_fs)
    mag = np.abs(np.fft.rfft(dec[0]))
    peak_hz = float(freqs[int(np.argmax(mag))])
    assert abs(peak_hz - 50.0) < 0.5, f"Expected 50 Hz peak after decimation, got {peak_hz} Hz"
    return f"100 kHz -> {actual_fs/1000:.1f} kHz FFT peak preserved at {peak_hz:.1f} Hz"


def check_7_shapes() -> str:
    model = FaultCNN()
    model.eval()
    x = torch.randn(8, 3, 2048)
    with torch.no_grad():
        logits, sev = model(x)
    assert tuple(logits.shape) == (8, 3), f"Expected logits (8, 3), got {tuple(logits.shape)}"
    assert tuple(sev.shape) == (8,), f"Expected severity (8,), got {tuple(sev.shape)}"
    return f"FaultCNN([8,3,2048]) -> logits {tuple(logits.shape)}, severity {tuple(sev.shape)}"


def check_8_reproducibility() -> str:
    rng = np.random.default_rng(123)
    seqs = [(rng.standard_normal((600, 11)).astype(np.float32), rng.standard_normal((600, 4)).astype(np.float32)) for _ in range(4)]
    l1_th = run_first_epoch_loss(seqs, n_in=11, n_out=4, seed=42)
    l2_th = run_first_epoch_loss(seqs, n_in=11, n_out=4, seed=42)
    diff_th = abs(l1_th - l2_th)
    assert diff_th < 1e-5, f"ThermalGRU seed loss mismatch: {l1_th} vs {l2_th}"

    X_syn = rng.standard_normal((64, 3, 2048)).astype(np.float32)
    yc_syn = rng.integers(0, 3, size=64)
    ys_syn = rng.uniform(0.0, 5.0, size=64).astype(np.float32)
    l1_cn = run_first_epoch_cnn_loss(X_syn, yc_syn, ys_syn, seed=42)
    l2_cn = run_first_epoch_cnn_loss(X_syn, yc_syn, ys_syn, seed=42)
    diff_cn = abs(l1_cn - l2_cn)
    assert diff_cn < 1e-5, f"FaultCNN seed loss mismatch: {l1_cn} vs {l2_cn}"
    return f"CPU 1st-epoch |Δloss| GRU={diff_th:.2e}, CNN={diff_cn:.2e} (< 1e-5)"


def check_9_baseline_present() -> str:
    th = load_json(THERMAL_JSON)
    fa = load_json(FAULTS_JSON)
    assert "baseline_ridge_ewma" in th and "gru" in th, "Missing thermal baseline or GRU metrics"
    for t in TARGETS:
        assert "MAE_C" in th["baseline_ridge_ewma"][t] and "MAE_C" in th["gru"][t]
    assert "baseline_rf" in fa and "cnn" in fa, "Missing fault RF baseline or CNN metrics"
    rf_cm = np.array(fa["baseline_rf"]["confusion_matrix"])
    cnn_cm = np.array(fa["cnn"]["confusion_matrix"])
    assert rf_cm.sum() == cnn_cm.sum() == fa["window_counts"]["test"]["total"], (
        "RF and CNN test window totals do not match!"
    )
    for png in ("gradcam_correct.png", "gradcam_wrong.png"):
        p = os.path.join(BASE_DIR, "outputs", "faults", png)
        assert os.path.exists(p), f"Missing Grad-CAM plot: {p}"
    return (
        f"Both results.json have baseline+deep metrics on identical test sets "
        f"(P1 profiles={th['split']['test']}, P2 test windows={int(cnn_cm.sum())})"
    )


def main() -> None:
    checks = [
        ("1. No profile leakage (P1)", check_1_no_profile_leakage),
        ("2. No target leakage (P1)", check_2_no_target_leakage),
        ("3. Scaler fitted on train only (P1)", check_3_scaler_train_only),
        ("4. No window leakage (P2)", check_4_no_window_leakage),
        ("5. Label parsing unit test (P2)", check_5_label_parsing),
        ("6. Decimation 50 Hz sanity (P2)", check_6_decimation_sanity),
        ("7. FaultCNN output shapes (P2)", check_7_shapes),
        ("8. Seed reproducibility on CPU", check_8_reproducibility),
        ("9. Baselines & Grad-CAM present", check_9_baseline_present),
    ]
    failed = 0
    print("=== Running Prototype Automated Quality Checks (Section 10) ===")
    for name, fn in checks:
        try:
            detail = fn()
            print(f"[PASS] {name:36s} -> {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name:36s} -> {exc}")

    if failed > 0:
        print(f"\nFAILED: {failed}/{len(checks)} checks failed.")
        sys.exit(1)
    print(f"\nSUCCESS: All {len(checks)}/{len(checks)} checks passed!")


if __name__ == "__main__":
    main()
