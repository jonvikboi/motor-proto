"""P3 Explainability: 1D Grad-CAM + input-gradient frequency spectrum.
Usage: python explain.py --out outputs/faults
"""
import argparse
import os

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", ".mplconfig"),
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import get_device, save_json, set_seed
from faults import CLASSES, FaultCNN


def gradcam_1d(model: torch.nn.Module, x: torch.Tensor, target_class: int) -> np.ndarray:
    """Grad-CAM for 1D CNN. x: [1, 3, T]. Returns a CAM of length T in [0, 1]."""
    acts, grads = {}, {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval()
    model.zero_grad()
    logits, _ = model(x)
    logits[0, target_class].backward()
    h1.remove()
    h2.remove()
    w = grads["g"].mean(dim=2, keepdim=True)  # channel weights
    cam = F.relu((w * acts["a"]).sum(dim=1, keepdim=True))  # [1, 1, t']
    cam = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def gradient_spectrum(model: torch.nn.Module, x: torch.Tensor, target_class: int, fs: float):
    """Which FREQUENCIES drove the decision: FFT of (input x gradient)."""
    model.eval()
    model.zero_grad()
    x = x.clone().detach().requires_grad_(True)
    logits, _ = model(x)
    logits[0, target_class].backward()
    sal = (x * x.grad)[0].detach().cpu().numpy()  # [3, T]
    spec = np.abs(np.fft.rfft(sal, axis=1)).mean(axis=0)
    freqs = np.fft.rfftfreq(sal.shape[1], 1.0 / fs)
    return freqs, spec


def estimate_fundamental_hz(win: np.ndarray, fs: float) -> float:
    """Find fundamental supply frequency (< 500 Hz) from 3-phase current FFT peak."""
    fft_mag = np.abs(np.fft.rfft(win, axis=-1)).mean(axis=0)
    freqs = np.fft.rfftfreq(win.shape[-1], 1.0 / fs)
    valid = np.where((freqs >= 5.0) & (freqs < 500.0))[0]
    k = int(valid[int(np.argmax(fft_mag[valid]))])
    return float(freqs[k])


def plot_explanation(
    win: np.ndarray,
    cam: np.ndarray,
    freqs: np.ndarray,
    spec: np.ndarray,
    fs: float,
    f0_hz: float,
    title: str,
    save_path: str,
) -> dict:
    """Plot 3-phase currents with Grad-CAM shaded behind (top) and 0-1000 Hz gradient spectrum (bottom)."""
    t_ms = np.arange(win.shape[-1]) / fs * 1000.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), gridspec_kw={"height_ratios": [1.25, 1.0]})

    y_min = float(win.min()) - 0.25
    y_max = float(win.max()) + 0.25
    im = ax1.imshow(
        cam[None, :],
        aspect="auto",
        extent=[float(t_ms[0]), float(t_ms[-1]), y_min, y_max],
        cmap="YlOrRd",
        alpha=0.45,
        vmin=0.0,
        vmax=1.0,
        origin="lower",
    )
    colors = ["#1f77b4", "#2ca02c", "#9467bd"]
    labels = ["Phase A ($i_a$)", "Phase B ($i_b$)", "Phase C ($i_c$)"]
    for ch in range(3):
        ax1.plot(t_ms, win[ch], color=colors[ch], lw=1.0, alpha=0.9, label=labels[ch])
    ax1.set_xlim(float(t_ms[0]), float(t_ms[-1]))
    ax1.set_ylim(y_min, y_max)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Normalized Current (p.u. RMS)")
    ax1.set_title(title, fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.85)
    cbar = fig.colorbar(im, ax=ax1, pad=0.015, fraction=0.025)
    cbar.set_label("Grad-CAM [0-1]", fontsize=9)

    mask_1k = freqs <= 1000.0
    f_plot = freqs[mask_1k]
    s_plot = spec[mask_1k]
    ax2.plot(f_plot, s_plot, color="#111827", lw=1.3, label="|FFT(input × grad)|")
    ax2.fill_between(f_plot, 0.0, s_plot, color="#3b82f6", alpha=0.20)
    ax2.axvline(f0_hz, color="#dc2626", ls="--", lw=1.4, label=f"Fundamental $f_1$ = {f0_hz:.1f} Hz")
    if 3.0 * f0_hz <= 1000.0:
        ax2.axvline(3.0 * f0_hz, color="#d97706", ls=":", lw=1.4, label=f"3rd Harmonic $3f_1$ = {3.0*f0_hz:.1f} Hz")
    ax2.set_xlim(0.0, 1000.0)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Saliency Magnitude")
    ax2.set_title("Input-Gradient Frequency Spectrum (0 – 1000 Hz)", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)

    top_idx = np.argsort(s_plot)[::-1][:3]
    return {
        "fundamental_hz": f0_hz,
        "third_harmonic_hz": 3.0 * f0_hz,
        "top_saliency_freqs_hz": [float(f_plot[i]) for i in top_idx],
        "top_saliency_magnitudes": [float(s_plot[i]) for i in top_idx],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/faults")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    set_seed(a.seed)
    device = get_device()

    ckpt_path = os.path.join(a.out, "fault_cnn.pt")
    npz_path = os.path.join(a.out, "sample_windows.npz")
    if not os.path.exists(ckpt_path) or not os.path.exists(npz_path):
        raise FileNotFoundError(f"Expected {ckpt_path} and {npz_path}. Run faults.py first.")

    data = np.load(npz_path, allow_pickle=True)
    windows = data["windows"]
    y_true = data["y_true"]
    sev_true = data["sev_true"]
    probs = data["cnn_probs"]
    y_pred = data["cnn_pred"]
    sev_pred = data["cnn_sev"]
    fs = float(data["fs"])
    source_files = data["source_files"] if "source_files" in data else np.array([""] * len(windows))

    model = FaultCNN(n_ch=3, n_cls=len(CLASSES), dropout=0.3).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    # 1. Pick a confident correct prediction (preferring faulty class to inspect fault signature)
    correct_faulty = np.where((y_pred == y_true) & (y_true != 0))[0]
    correct_any = np.where(y_pred == y_true)[0]
    pool_c = correct_faulty if len(correct_faulty) > 0 else correct_any
    idx_correct = int(pool_c[int(np.argmax(probs[pool_c, y_pred[pool_c]]))])

    # 2. Pick a wrong prediction (or if 0 misclassifications exist, lowest confidence margin with explicit note)
    wrong_pool = np.where(y_pred != y_true)[0]
    if len(wrong_pool) > 0:
        idx_wrong = int(wrong_pool[int(np.argmax(probs[wrong_pool, y_pred[wrong_pool]]))])
        wrong_is_misclassified = True
    else:
        sorted_p = np.sort(probs, axis=-1)
        margins = sorted_p[:, -1] - sorted_p[:, -2]
        idx_wrong = int(np.argmin(margins))
        wrong_is_misclassified = False
        print("NOTE: 0 misclassified windows in sample_windows.npz; using lowest-margin borderline window for gradcam_wrong.png.")

    summary = {}
    for tag, idx, fname in [
        ("correct", idx_correct, "gradcam_correct.png"),
        ("wrong", idx_wrong, "gradcam_wrong.png"),
    ]:
        win = windows[idx]
        tc = int(y_pred[idx])
        xt = torch.tensor(win[None], dtype=torch.float32, device=device)
        cam = gradcam_1d(model, xt, tc)
        freqs, spec = gradient_spectrum(model, xt, tc, fs)
        f0 = estimate_fundamental_hz(win, fs)
        status_lbl = (
            "CORRECT"
            if int(y_pred[idx]) == int(y_true[idx])
            else "WRONG"
        )
        if tag == "wrong" and not wrong_is_misclassified:
            status_lbl = "BORDERLINE (0 test errors)"
        title = (
            f"[{status_lbl}] Sample #{idx} ({source_files[idx]}) | True: {CLASSES[int(y_true[idx])]} ({sev_true[idx]:.2f}%) "
            f"→ Pred: {CLASSES[tc]} (p={probs[idx, tc]:.2f}, sev={sev_pred[idx]:.2f}%)"
        )
        out_png = os.path.join(a.out, fname)
        spec_info = plot_explanation(win, cam, freqs, spec, fs, f0, title, out_png)
        summary[tag] = {
            "sample_index": idx,
            "source_file": str(source_files[idx]),
            "true_class": CLASSES[int(y_true[idx])],
            "pred_class": CLASSES[tc],
            "pred_prob": float(probs[idx, tc]),
            "true_severity_pct": float(sev_true[idx]),
            "pred_severity_pct": float(sev_pred[idx]),
            "is_misclassified": bool(int(y_pred[idx]) != int(y_true[idx])),
            "png": fname,
            **spec_info,
        }
        print(
            f"Saved {out_png}: sample=#{idx}, true={summary[tag]['true_class']} -> pred={summary[tag]['pred_class']}, "
            f"f1={f0:.1f} Hz, top saliency freqs={[round(f, 1) for f in spec_info['top_saliency_freqs_hz']]} Hz"
        )

    save_json(summary, os.path.join(a.out, "explain_summary.json"))


if __name__ == "__main__":
    main()
