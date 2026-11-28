"""P4 Streamlit Dashboard: replays unseen thermal profiles and current fault windows from saved outputs.
Usage: streamlit run app.py
"""
import json
import os
import time

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", ".mplconfig"),
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Motor Condition Monitoring — Prototype", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
THERMAL_DIR = os.path.join(BASE_DIR, "outputs", "thermal")
FAULTS_DIR = os.path.join(BASE_DIR, "outputs", "faults")

TARGET_LABELS = {
    "pm": "Rotor Permanent Magnet (pm)",
    "stator_winding": "Stator Winding",
    "stator_tooth": "Stator Tooth",
    "stator_yoke": "Stator Yoke",
}


@st.cache_data
def load_json_file(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_thermal_predictions(path: str):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data
def load_fault_samples(path: str):
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def render_thermal_chart(df_p: pd.DataFrame, target: str, limit_c: float, cursor_s: float | None = None):
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    sub = df_p if cursor_s is None else df_p[df_p["t_s"] <= cursor_s]
    ax.plot(sub["t_s"] / 60.0, sub[f"{target}_true"], label="Measured (Bench Sensor)", color="#111827", lw=1.6)
    ax.plot(sub["t_s"] / 60.0, sub[f"{target}_gru"], label="GRU Virtual Sensor", color="#2563eb", lw=1.5)
    ax.plot(
        sub["t_s"] / 60.0,
        sub[f"{target}_baseline"],
        label="Ridge + EWMA Baseline",
        color="#9ca3af",
        ls="--",
        lw=1.3,
    )
    ax.axhline(limit_c, color="#dc2626", ls="--", lw=1.4, label=f"Thermal Limit ({limit_c:.1f} °C)")
    if cursor_s is not None:
        ax.axvline(cursor_s / 60.0, color="#16a34a", lw=1.5, alpha=0.8, label=f"Cursor ({cursor_s/60.0:.1f} min)")
    ax.set_xlim(0.0, float(df_p["t_s"].max()) / 60.0)
    y_vals = np.concatenate([df_p[f"{target}_true"], df_p[f"{target}_gru"], df_p[f"{target}_baseline"], [limit_c]])
    ax.set_ylim(float(np.min(y_vals)) - 3.0, float(np.max(y_vals)) + 5.0)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Held-out Profile {int(df_p['profile_id'].iloc[0])} — {TARGET_LABELS.get(target, target)}")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


st.title("Non-Invasive Motor Condition Monitoring — Prototype")
st.caption("Deep Learning Virtual Thermal Sensing (GRU) & Stator Fault Diagnosis (Multi-Task 1D CNN) on Unseen Recordings")

tab1, tab2, tab3 = st.tabs(["Tab 1 · Thermal Replay", "Tab 2 · Fault Diagnosis", "Tab 3 · Results & Splits"])

# ==================== TAB 1: THERMAL REPLAY ====================
with tab1:
    th_res = load_json_file(os.path.join(THERMAL_DIR, "results.json"))
    th_df = load_thermal_predictions(os.path.join(THERMAL_DIR, "test_predictions.csv"))
    if th_res is None or th_df is None:
        st.warning("Thermal outputs not found in `outputs/thermal/`. Run `python thermal.py` first.")
    else:
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.6, 1.2, 1.0])
        profiles = sorted(th_df["profile_id"].unique().tolist())
        sel_prof = ctrl1.selectbox("Held-out Test Profile ID", profiles)
        sel_target = ctrl2.selectbox(
            "Target Component",
            options=list(TARGET_LABELS.keys()),
            format_func=lambda k: TARGET_LABELS[k],
        )
        thermal_limit = ctrl3.number_input("Thermal Limit (°C)", min_value=40.0, max_value=220.0, value=120.0, step=5.0)
        ctrl4.write("")
        ctrl4.write("")
        play_clicked = ctrl4.button("▶ Play Replay", width="stretch")

        df_p = th_df[th_df["profile_id"] == sel_prof].reset_index(drop=True)
        y_t = df_p[f"{sel_target}_true"].to_numpy()
        y_g = df_p[f"{sel_target}_gru"].to_numpy()
        y_b = df_p[f"{sel_target}_baseline"].to_numpy()
        gru_mae = float(np.abs(y_g - y_t).mean())
        base_mae = float(np.abs(y_b - y_t).mean())
        hot_mask = y_t >= np.quantile(y_t, 0.9)
        gru_under = float(max(0.0, -(y_g[hot_mask] - y_t[hot_mask]).min()))
        base_under = float(max(0.0, -(y_b[hot_mask] - y_t[hot_mask]).min()))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GRU Profile MAE", f"{gru_mae:.2f} °C", delta=f"{gru_mae - base_mae:+.2f} °C vs Ridge", delta_color="inverse")
        m2.metric("Ridge Baseline MAE", f"{base_mae:.2f} °C")
        m3.metric("GRU Hot-10% Max Underestimate", f"{gru_under:.2f} °C")
        m4.metric("Profile Duration", f"{df_p['t_s'].max()/60.0:.1f} min ({len(df_p):,} samples)")

        chart_slot = st.empty()
        if play_clicked:
            max_t = float(df_p["t_s"].max())
            n_frames = 30
            for cursor in np.linspace(max(10.0, max_t / n_frames), max_t, n_frames):
                fig = render_thermal_chart(df_p, sel_target, thermal_limit, cursor_s=float(cursor))
                chart_slot.pyplot(fig)
                plt.close(fig)
                time.sleep(0.1)
        else:
            fig = render_thermal_chart(df_p, sel_target, thermal_limit, cursor_s=None)
            chart_slot.pyplot(fig)
            plt.close(fig)

# ==================== TAB 2: FAULT DIAGNOSIS ====================
with tab2:
    fa_res = load_json_file(os.path.join(FAULTS_DIR, "results.json"))
    fa_npz = load_fault_samples(os.path.join(FAULTS_DIR, "sample_windows.npz"))
    exp_sum = load_json_file(os.path.join(FAULTS_DIR, "explain_summary.json"))

    if fa_res is None or fa_npz is None:
        st.warning("Fault outputs not found in `outputs/faults/`. Run `python faults.py` and `python explain.py` first.")
    else:
        classes = [str(c) for c in fa_npz["classes"]]
        windows = fa_npz["windows"]
        y_true = fa_npz["y_true"]
        sev_true = fa_npz["sev_true"]
        cnn_probs = fa_npz["cnn_probs"]
        cnn_pred = fa_npz["cnn_pred"]
        cnn_sev = fa_npz["cnn_sev"]
        rf_pred = fa_npz["rf_pred"]
        fs = float(fa_npz["fs"])
        sources = fa_npz["source_files"] if "source_files" in fa_npz else [""] * len(windows)

        gradcam_map = {}
        if exp_sum:
            for tag in ("correct", "wrong"):
                if tag in exp_sum:
                    gradcam_map[int(exp_sum[tag]["sample_index"])] = (tag, os.path.join(FAULTS_DIR, exp_sum[tag]["png"]))

        def fmt_win(i: int) -> str:
            ok = "✓" if int(cnn_pred[i]) == int(y_true[i]) else "✗"
            cam_badge = f" [Grad-CAM: {gradcam_map[i][0]}]" if i in gradcam_map else ""
            return (
                f"Window #{i:02d} [{ok}] | True: {classes[int(y_true[i])]} ({sev_true[i]:.2f}%) "
                f"| Pred: {classes[int(cnn_pred[i])]} ({cnn_sev[i]:.2f}%){cam_badge}"
            )

        sel_idx = st.selectbox("Select Held-out Sample Window", list(range(len(windows))), format_func=fmt_win)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Condition", f"{classes[int(y_true[sel_idx])]}")
        c2.metric("1D CNN Prediction", f"{classes[int(cnn_pred[sel_idx])]} ({cnn_probs[sel_idx, int(cnn_pred[sel_idx])]*100:.1f}%)")
        c3.metric("Predicted vs True Severity", f"{cnn_sev[sel_idx]:.2f} %", delta=f"True: {sev_true[sel_idx]:.2f} %", delta_color="off")
        c4.metric("RF Baseline Prediction", f"{classes[int(rf_pred[sel_idx])]}")

        col_wave, col_prob = st.columns([2.1, 1.0])
        with col_wave:
            w = windows[sel_idx]
            t_ms = np.arange(w.shape[-1]) / fs * 1000.0
            fig_w, ax_w = plt.subplots(figsize=(8.5, 3.6))
            for ch, lbl, col in zip(range(3), ["Phase A", "Phase B", "Phase C"], ["#1f77b4", "#2ca02c", "#9467bd"]):
                ax_w.plot(t_ms, w[ch], label=lbl, lw=1.0, color=col)
            ax_w.set_xlabel("Time (ms)")
            ax_w.set_ylabel("Normalized Current (p.u. RMS)")
            ax_w.set_title(f"3-Phase Stator Current Window #{sel_idx} ({sources[sel_idx]})")
            ax_w.legend(loc="upper right", ncol=3, fontsize=8.5)
            ax_w.grid(True, alpha=0.25)
            fig_w.tight_layout()
            st.pyplot(fig_w)
            plt.close(fig_w)

        with col_prob:
            fig_p, ax_p = plt.subplots(figsize=(4.2, 3.6))
            bars = ax_p.bar(classes, cnn_probs[sel_idx], color=["#16a34a", "#f59e0b", "#dc2626"])
            ax_p.set_ylim(0.0, 1.08)
            ax_p.set_ylabel("Probability")
            ax_p.set_title("1D CNN Class Probabilities")
            for bar, pval in zip(bars, cnn_probs[sel_idx]):
                ax_p.text(bar.get_x() + bar.get_width() / 2.0, pval + 0.02, f"{pval:.2f}", ha="center", fontsize=9)
            fig_p.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        if sel_idx in gradcam_map:
            tag, png_path = gradcam_map[sel_idx]
            if os.path.exists(png_path):
                st.subheader(f"Saved P3 Explainability Figure (`gradcam_{tag}.png`)")
                st.image(png_path, width="stretch")

# ==================== TAB 3: RESULTS & SPLITS ====================
with tab3:
    th_res = load_json_file(os.path.join(THERMAL_DIR, "results.json"))
    fa_res = load_json_file(os.path.join(FAULTS_DIR, "results.json"))

    st.subheader("P1 · Thermal Virtual Sensor (Held-out Test Profiles)")
    if th_res:
        rows_th = []
        for t in th_res["targets"]:
            rows_th.append(
                {
                    "Target": TARGET_LABELS.get(t, t),
                    "Ridge + EWMA MAE (°C)": round(th_res["baseline_ridge_ewma"][t]["MAE_C"], 3),
                    "GRU MAE (°C)": round(th_res["gru"][t]["MAE_C"], 3),
                    "Ridge Hot-10% Max Underest (°C)": round(th_res["baseline_ridge_ewma"][t]["max_underestimate_hot10pct_C"], 3),
                    "GRU Hot-10% Max Underest (°C)": round(th_res["gru"][t]["max_underestimate_hot10pct_C"], 3),
                }
            )
        rows_th.append(
            {
                "Target": "Mean across 4 targets",
                "Ridge + EWMA MAE (°C)": round(th_res["baseline_ridge_ewma"]["mean_MAE_C"], 3),
                "GRU MAE (°C)": round(th_res["gru"]["mean_MAE_C"], 3),
                "Ridge Hot-10% Max Underest (°C)": None,
                "GRU Hot-10% Max Underest (°C)": None,
            }
        )
        st.dataframe(pd.DataFrame(rows_th), width="stretch", hide_index=True)
        with st.expander("P1 Profile Split IDs (Disjoint Drive Cycles)"):
            st.json(th_res["split"])
    else:
        st.info("No thermal `results.json` found.")

    st.subheader("P2 · Stator-Fault Diagnosis (Held-out Test Time-Blocks)")
    if fa_res:
        rf_m = fa_res["baseline_rf"]
        cnn_m = fa_res["cnn"]
        df_fa = pd.DataFrame(
            [
                {
                    "Model": "Random Forest (FFT + |I2|/|I1|)",
                    "Test Macro-F1": round(rf_m["macro_f1"], 4),
                    "Test Accuracy": round(rf_m["accuracy"], 4),
                    "Faulty Severity MAE (%)": "N/A (classifier only)",
                    "Faulty Severity Spearman ρ": "N/A",
                },
                {
                    "Model": "1D CNN Multi-Task",
                    "Test Macro-F1": round(cnn_m["macro_f1"], 4),
                    "Test Accuracy": round(cnn_m["accuracy"], 4),
                    "Faulty Severity MAE (%)": f"{cnn_m['severity']['faulty_MAE_pct']:.3f}",
                    "Faulty Severity Spearman ρ": f"{cnn_m['severity']['faulty_spearman']:.4f}",
                },
            ]
        )
        st.dataframe(df_fa, width="stretch", hide_index=True)

        cm1, cm2 = st.columns(2)
        cls_names = fa_res["classes"]
        with cm1:
            st.markdown("**RF Baseline Confusion Matrix (counts)**")
            st.dataframe(pd.DataFrame(rf_m["confusion_matrix"], index=cls_names, columns=cls_names))
        with cm2:
            st.markdown("**1D CNN Confusion Matrix (counts)**")
            st.dataframe(pd.DataFrame(cnn_m["confusion_matrix"], index=cls_names, columns=cls_names))

        if fa_res.get("cross_motor"):
            st.markdown("**Cross-Motor Generalisation (Trained on 1000 W → Tested on Unseen Motor)**")
            cm_rows = []
            for pwr, res_p in fa_res["cross_motor"].items():
                cm_rows.append(
                    {
                        "Target Motor": pwr,
                        "Total Windows": res_p["window_counts"]["total"],
                        "RF Macro-F1": round(res_p["baseline_rf"]["macro_f1"], 4),
                        "1D CNN Macro-F1": round(res_p["cnn"]["macro_f1"], 4),
                        "CNN Faulty Severity MAE (%)": round(res_p["cnn"]["severity"]["faulty_MAE_pct"], 3),
                        "CNN Severity Spearman ρ": round(res_p["cnn"]["severity"]["faulty_spearman"], 4),
                    }
                )
            st.dataframe(pd.DataFrame(cm_rows), width="stretch", hide_index=True)

        with st.expander("P2 Window Counts per Split & Honest Split Note"):
            st.caption(fa_res.get("split_note", ""))
            st.json(fa_res["window_counts"])
    else:
        st.info("No fault `results.json` found.")

st.divider()
st.caption("Prototype on public bench data. Not a certified protection system.")
