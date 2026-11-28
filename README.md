# Non-Invasive Motor Condition Monitoring — Prototype Slice

Small, honest working prototype for **Deep Learning-Based Non-Invasive Motor Condition Monitoring for Hidden Fault Estimation and Early Failure Prediction** (Phase 1 deliverable).

**Team:** Ankit Pai N (2462036) · Dean Joah Bell (2462061) · Evan K S (2462067) · Joshua Zachary Jose (2462093) · Shrayana K S (2462149)

---

## 1. Datasets & Data Audit Notes

The two prototype paths model **different bench motors** and are **never merged** into one table; they meet only in the Streamlit dashboard.

1. **P1 · Electric Motor Temperature (Paderborn University LEA / Kaggle)**
   - **Link:** https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
   - **File:** `data/emt/measures_v2.csv` (`1,330,816` rows at `2 Hz`, 52 kW water-cooled PMSM, `69` distinct drive profiles).
   - **Inputs (11 features):** `u_d, u_q, i_d, i_q, motor_speed, coolant, ambient` + engineered `i_s`, `u_s`, `p_el`, `i_s_w` (`torque` excluded by default; optional via `--use-torque`).
   - **Targets (4 temperatures, °C):** `pm` (rotor permanent magnet), `stator_winding`, `stator_tooth`, `stator_yoke`.

2. **P2 · KAIST PMSM Stator-Fault Dataset (Jung et al., *Data in Brief* 2023 / Mendeley Data v5)**
   - **Link:** https://data.mendeley.com/datasets/rgn5brrgrn (`DOI: 10.17632/rgn5brrgrn`)
   - **Files:** `data/kaist_pmsm/1000W_*_current_*.tdms` (1.0 kW PMSM, 3-phase current at `100 kHz`, `120 s` per recording, decimated $10\times$ with zero-phase FIR anti-aliasing to `10 kHz`).
   - **Inspected TDMS facts (`faults.py --inspect`):**
     - Current channels in positive-sequence $(A, B, C)$ order: `Log/cDAQ1Mod2/ai0`, `Log/cDAQ1Mod2/ai2`, `Log/cDAQ1Mod2/ai3` (`wf_increment = 1e-5 s` $\rightarrow f_s = 100\text{ kHz}$, unit `A`, DC-coupled NI 9775 module).
     - Electrical fundamental frequency: $f_1 \approx 200.2\text{ Hz}$ ($3f_1 \approx 600.6\text{ Hz}$); each `2048`-sample window at `10 kHz` (`204.8 ms`) spans $\approx 41$ electrical cycles.
     - **Healthy de-duplication:** `1000W_0_00_current_intercoil.tdms` and `1000W_0_00_current_interturn.tdms` are identical arrays; `faults.py` automatically skips the duplicate, leaving **15 unique recordings** (1 healthy, 7 inter-turn severities `2.26%–21.69%`, 7 inter-coil severities `0.68%–7.56%`).
     - **Filename quirk handled:** `1000W_1.01_current_intercoil.tdms` uses a literal `.` instead of `_` in the severity token; `parse_filename` supports both `[_.]`.

---

## 2. Disjoint Splits

### P1 · Whole-Profile Split (`profile_id`)
- **Train (63 profiles):** `[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 27, 29, 30, 32, 36, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 53, 55, 56, 57, 58, 59, 61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 78, 79, 80, 81]`
- **Validation (3 profiles):** `[31, 54, 44]`
- **Held-out Test (3 profiles):** `[60, 62, 74]` (`14,543`, `25,600`, and `27,032` samples — `9.33 hours` of unseen continuous operation)

### P2 · Chronological Time-Block Split per Recording (`70% / 15% / 15%` + 1-window `2048`-sample gaps)
| Split | Healthy | Inter-turn | Inter-coil | Total Windows | Overlap |
|---|---:|---:|---:|---:|---|
| **Train** | 816 | 5,870 | 6,065 | **12,751** | 50% (`stride=1024`) |
| **Validation** | 87 | 627 | 648 | **1,362** | 0% (`stride=2048`) |
| **Held-out Test** | 87 | 627 | 648 | **1,362** | 0% (`stride=2048`) |

---

## 3. Held-Out Evaluation Results

### 3.1 P1 · Thermal Virtual Sensor (`outputs/thermal/results.json`)

| Target Component | Ridge + EWMA MAE (°C) | GRU MAE (°C) | Ridge Hot-10% Max Underest. (°C) | GRU Hot-10% Max Underest. (°C) |
|---|---:|---:|---:|---:|
| Rotor Magnet (`pm`) | **2.14** | 6.19 | 9.04 | **9.03** |
| Stator Winding (`stator_winding`) | **2.21** | 3.42 | 17.98 | **11.50** |
| Stator Tooth (`stator_tooth`) | **1.49** | 2.41 | 9.83 | **7.78** |
| Stator Yoke (`stator_yoke`) | **1.17** | 1.89 | 15.04 | **4.86** |
| **Mean across 4 targets** | **1.75** | 3.48 | — | — |

**Honest takeaway (P1):** On overall profile MAE, the Ridge + EWMA baseline (`1.75 °C`, tuned $\alpha = 100$) outperforms the prototype 2-layer GRU (`3.48 °C`) because EWMA explicitly provides up to `9,480` samples (`79 min`) of thermal history, whereas truncated BPTT trains on `1,024`-sample (`8.5 min`) chunks with a `128`-sample (`1.07 min`) zero-state burn-in — shorter than the rotor magnet (`pm`) thermal time constant (`~45–60 min`). However, on the **safety-critical hottest-10% max underestimate** metric (where under-predicting peak winding heat risks insulation failure), the nonlinear GRU **beats Ridge on all four targets**, cutting worst-case hot-winding underestimation from `17.98 °C` down to `11.50 °C` and stator-yoke underestimation from `15.04 °C` down to `4.86 °C`. Next tuning steps for Phase 3 (Module B): longer chunks (`4096+` samples), `--use-torque`, `hidden=128`, TCN with $\ge 1\text{ h}$ receptive field, and lumped-parameter Thermal Neural Network (TNN) physics loss.

---

### 3.2 P2 · Stator-Fault Diagnosis (`outputs/faults/results.json`)

| Model | Test Macro-F1 | Test Accuracy | Healthy F1 | Inter-turn F1 | Inter-coil F1 | Faulty Severity MAE (%) | Faulty Severity Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (`FFT + |I2|/|I1|`)** | **0.9680** | **95.74%** | **0.9943** | **0.9558** | **0.9540** | — | — |
| **Multi-task 1D CNN** | 0.8642 | 92.88% | 0.7111 | 0.9530 | 0.9284 | **1.97%** | **0.8078** ($p < 10^{-293}$) |

**Confusion Matrices on Identical Test Windows ($N = 1,362$, rows = true, cols = predicted `[healthy, interturn, intercoil]`):**
- **RF Baseline:** `[[87, 0, 0], [0, 616, 11], [1, 46, 601]]`
- **1D CNN:** `[[48, 0, 39], [0, 588, 39], [0, 19, 629]]`

**Honest takeaway (P2):** Although the 1D CNN reached `0.9922` validation macro-F1, its held-out test macro-F1 dropped to `0.8642` vs. `0.9680` for the EEE feature-engineered Random Forest (primarily because `39/87` late-recording `healthy` test windows were misclassified as mild `intercoil`). At the same time, the multi-task 1D CNN adds continuous severity grading across the `1,275` faulty test windows with `1.97%` MAE and strong monotonic rank correlation ($\rho = 0.8078$).

---

## 4. P3 · Grad-CAM & Frequency-Domain Explainability (`outputs/faults/gradcam_*.png`)

Examining `gradcam_correct.png` (`Sample #19`, `1000W_1_34_current_intercoil.tdms`, true/predicted `intercoil`) shows that the 1D CNN's input-gradient spectrum peaks sharply at the physical supply fundamental ($f_1 = 200.2\text{ Hz}$) and its 2nd harmonic ($400.4\text{ Hz}$, with secondary energy at $3f_1 = 600.6\text{ Hz}$), matching expected stator winding asymmetry signatures. In contrast, on `gradcam_wrong.png` (`Sample #38`, `1000W_6_48_current_interturn.tdms`, true `interturn` misclassified as `intercoil`), strong gradient attribution appears right at **$0.0\text{ Hz}$ (DC offset)** and **$991.2\text{ Hz}$** alongside $200.2\text{ Hz}$. This directly diagnoses a **sensor DC-bias shortcut**: the NI 9775 current channels are DC-coupled with small per-channel offsets (`~10–39 mA`) that drift slightly over the `120 s` run, fooling the raw-waveform CNN in the final `15%` test block while leaving the AC-only (`>= 10 Hz`) FFT Random Forest immune. Removing per-window per-phase mean (DC detrending) before CNN ingestion is therefore our top data-hygiene fix for Phase 2/4.

---

## 5. Slide 24 Copy-Paste Summary (Replacing Deck Mock-Up)

> **Prototype Results (Unseen Data):**
> - **P1 Thermal (`measures_v2.csv`, 3 unseen drive profiles = 9.3 h):** Ridge+EWMA mean MAE **1.75 °C** vs. 2-layer GRU **3.48 °C** (79 min EWMA span vs. 8.5 min BPTT chunk), **but GRU beats Ridge on worst-case hot-10% underestimation across all 4 targets** (winding: **11.50 °C vs. 17.98 °C**; yoke: **4.86 °C vs. 15.04 °C**).
> - **P2 Stator Faults (KAIST 1.0 kW PMSM, 1,362 unseen test windows):** FFT + $|I_2|/|I_1|$ Random Forest **0.968 macro-F1** (95.7% acc) vs. Multi-task 1D CNN **0.864 macro-F1** (92.9% acc) + **1.97% severity MAE** ($\rho = 0.81$).
> - **P3 Grad-CAM Diagnosis:** Correct CNN predictions lock onto $f_1 = 200\text{ Hz}$ & harmonics; misclassified windows expose a $0\text{ Hz}$ DC-offset shortcut in DC-coupled bench sensors — explaining why the $\ge 10\text{ Hz}$ FFT baseline won and motivating per-phase DC detrending.

---

## 6. Run Commands

Run from inside `motor_proto/`:

```bash
pip install -r requirements.txt
python faults.py --inspect data/kaist_pmsm/1000W_0_00_current_intercoil.tdms
python thermal.py --csv data/emt/measures_v2.csv --out outputs/thermal
python faults.py --config config.yaml --out outputs/faults
python explain.py --out outputs/faults
python checks.py
streamlit run app.py        # or: python -m streamlit run app.py
```

---

## 7. Team Ownership (Prototype)

| Member | Prototype Task |
|---|---|
| **Ankit Pai N (2462036)** | Data download, `--inspect`, TDMS/CSV loaders, grouped/time-block splits, `checks.py` items 1–6 |
| **Dean Joah Bell (2462061)** | P1: thermal Ridge+EWMA baseline + stateful 2-layer GRU, thermal evaluation |
| **Evan K S (2462067)** | P2: EEE FFT + $|I_2|/|I_1|$ Random Forest baseline + multi-task 1D CNN |
| **Joshua Zachary Jose (2462093)** | P3: 1D Grad-CAM + input-gradient frequency spectrum, shortcut analysis |
| **Shrayana K S (2462149)** | P4: Streamlit replay dashboard (`app.py`), `README.md`, Slide 24 metrics table |

---

## 8. Limitations
- **Time-block split in P2:** Splitting a single steady-state `120 s` recording chronologically (`70/15/15` with 1-window gaps) is weaker than evaluating across independent recordings or different motor power ratings (`1.0 kW → 1.5/3.0 kW`, planned in Phase 4–5).
- **Single motor per path:** P1 (`52 kW` PMSM) and P2 (`1.0 kW` PMSM) come from separate laboratory test benches under controlled operating conditions.
- **Safety disclaimer:** Prototype on public bench data. Not a certified protection system.
