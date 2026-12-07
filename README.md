<div align="center">

# 🧠 Longitudinal Dream Dynamics
### Semantic Vector Analysis of Agency vs. Helplessness Across Multi-Decade Corpora

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Embeddings](https://img.shields.io/badge/Model-BAAI%2Fbge--large--en--v1.5-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/BAAI/bge-large-en-v1.5)
[![Corpus Size](https://img.shields.io/badge/DreamBank_Corpus-9%2C627_Reports-2E7D32?style=for-the-badge)](https://www.dreambank.net/)
[![Time Span](https://img.shields.io/badge/Max_Span-48.3_Years-6A1B9A?style=for-the-badge)](#)
[![Methodology](https://img.shields.io/badge/Framework-Quantitative_Cognitive_NLP-00838F?style=for-the-badge)](#)

*A computational cognitive science and quantitative psychology pipeline testing **Jungian Compensatory Homeostasis** against the **Cognitive Continuity Hypothesis** across longitudinal human dream series.*

</div>

---

## 💡 1. Motivation & Epistemic Philosophy

This project began as an independent exploratory research initiative—combining intellectual curiosity with a practical engineering goal: **establishing a rigorous, reproducible workflow for real-world semantic text analysis**.

At its core, this work bridges two distinct traditions that rarely intersect methodologically:

> * **Depth Psychology (Analytical Psychology):** Offers rich structural models of psychic regulation, emotional compensation, projection, and lifespan individuation—yet historically lacks scalable, falsifiable measurement instruments.
> * **Cognitive Science & Computational NLP:** Provides formal mathematical tools—high-dimensional dense vector embeddings, conceptual spaces, statistical confounder control, and time-series modeling—to operationalize and stress-test psychological hypotheses on naturalistic human narratives.

Rather than treating NLP as superficial keyword counting, this repository demonstrates a generalizable methodology for translating complex, subjective human constructs into **measurable geometric trajectories**—and subjecting them to strict statistical falsification.

---

## 🔬 2. Pipeline Architecture & Operationalization

Dream narratives are mapped into a **1,024-dimensional dense semantic space** (`BAAI/bge-large-en-v1.5`). Using **Semantic Axis Projection (Concept Activation Vectors)**, each dream is projected onto a normalized differential axis contrasting **Ego Agency & Mastery** against **Shadow Helplessness & Paralysis**, paired with a syntactic measure of **Ego Localization vs. Projection**.

```mermaid
flowchart LR
    A[DreamBank HTML<br/>6 Longitudinal Series] --> B[ETL & Regex Cleaning<br/>N = 9,627 Reports]
    B --> C[Dense Embeddings<br/>bge-large-en-v1.5 1024d]
    C --> D[Concept Activation Axis<br/>Agency vs. Helplessness]
    D --> E[Confounder Control<br/>Length Residualization & Ego Ratio]
    E --> F[Time-Series & Stress Tests<br/>ADF, OU, Multi-Scale, Partial Corr]
```

---

## 📊 3. Core Empirical Findings

### 1. Bounded Stationarity Without Pendulum Compensation
All longitudinal dream series are strictly stationary (`ADF p < 0.0001`), confirming that psychic states remain bounded around a stable personal equilibrium without long-term random-walk drift. However, dream-to-dream `Lag-1` autocorrelations show **zero evidence of negative compensatory reversals**.

### 2. Macro-Scale Continuity Inertia
Aggregating dream trajectories into weekly and monthly bins filters out single-night narrative noise and reveals strong positive serial dependence (**continuity inertia**) rather than monthly compensation:
* **Barb Sanders (`41.4 years`, `N = 4,015`):** Monthly `Lag-1` rises to **$r = +0.4904$** ($p < 0.0001$).
* **Izzy (`13.7 years`, `N = 3,931`):** Monthly `Lag-1` rises to **$r = +0.2790$** ($p = 0.0003$).

### 3. Methodological Confounder Control (Individuation Stress Test)
Controlling for longitudinal shifts in report length and lexical diversity (`Partial Spearman Correlation`) reverses apparent age-related volatility declines in most cohorts—for example, **Izzy** inverts from $\rho = -0.3929$ to **$\rho = +0.2982$** ($p < 0.0001$). This refutes universal age-related oscillation damping in dream texts and exposes linguistic length shifts as a critical confounder in longitudinal NLP.

### 4. Baseline Threat Bias & Ego Centrality
Five of the six cohorts exhibit a negative raw baseline on the Agency–Helplessness axis prior to within-subject standardization, aligning with evolutionary **Threat Simulation Theory**. Furthermore, syntactic Ego Localization (`I/me` vs. `he/she/they`) rises symmetrically at both extremes of the axis (`0.687` vs. `0.659` in neutral dreams), showing that the dream ego moves to center stage during intense agentic or threatening episodes.

---

## 📈 4. Visual Results

### 41-Year Longitudinal Trajectory (`Barb Sanders`, 1960–2001)
![Longitudinal Trajectory](figures/fig1_barb_sanders_41yr_trajectory.png)

### Multi-Scale Autocorrelation Comparison (Dream vs. Weekly vs. Monthly)
![Multi-Scale Autocorrelation](figures/fig2_multiscale_autocorrelation.png)

---

## 🗂️ 5. Repository Structure

```text
dream_research/
├── README.md                                 # Project philosophy, visual results, and execution guide
├── requirements.txt                          # Python dependencies for full reproducibility
├── docs/
│   ├── 01_research_protocol_and_progress.md  # Pre-registered research protocol & falsification contract
│   ├── 02_execution_and_pilot_findings.md    # Pilot diagnostics, projection theory & sanity checks
│   └── 03_final_paper_draft.md               # Complete scientific manuscript draft
├── data/
│   ├── raw/                                  # Local cache for raw DreamBank HTML files (gitignored)
│   └── processed/                            # Statistical summary CSVs (heavy embeddings gitignored)
├── figures/
│   ├── fig1_barb_sanders_41yr_trajectory.png # 41-year longitudinal trajectory plot (300 DPI)
│   └── fig2_multiscale_autocorrelation.png   # Multi-scale Lag-1 comparison plot (300 DPI)
└── scripts/
    ├── 00_inspect_raw.py                     # DOM inspection utility for DreamBank HTML structure
    ├── 01_fetch_and_clean.py                 # Stage 2: ETL pipeline, regex cleaning & lexical metrics
    ├── 02_semantic_thermometer.py            # Stage 3a: Dense vector projection & Z-score normalization
    ├── 03_pilot_diagnostics.py               # Stage 3b: Length residualization & Ego Localization ratio
    ├── 04_time_series_analysis.py            # Stage 4: AR(1), Ornstein-Uhlenbeck, ADF & surrogate tests
    ├── 05_stress_tests.py                    # Stage 5: Date sanitization, multi-scale & partial corr
    └── 06_generate_plots.py                  # Stage 6: Publication-ready figure generator
```

---

## ⚙️ 6. Installation & Reproduction Pipeline

### Prerequisites
* **Python 3.10+**
* Install all required packages:
```bash
pip install -r requirements.txt
```

### Step-by-Step Execution
Run the pipeline sequentially from the repository root (`dream_research/`):

1. **Fetch and Clean DreamBank Series** (`data/processed/dreams_cleaned.csv`)
   ```bash
   python scripts/01_fetch_and_clean.py
   ```
   *Downloads and locally caches 6 longitudinal series, strips researcher bracket codes (`[...]`), enforces a 25-word minimum threshold, and extracts dates and lexical diversity (`TTR`).*

2. **Compute Semantic Axis Projections** (`data/processed/dreams_scored.csv`)
   ```bash
   python scripts/02_semantic_thermometer.py
   ```
   *Encodes all 9,627 dreams using `BAAI/bge-large-en-v1.5`, projects vectors onto the normalized Agency–Helplessness axis, computes within-subject `Z-scores`, and validates extreme/neutral examples.*

3. **Run Pilot Diagnostics & Residualization** (`data/processed/dreams_pilot_ready.csv`)
   ```bash
   python scripts/03_pilot_diagnostics.py
   ```
   *Removes residual word-count bias via linear regression (`z_axis_clean`) and computes the syntactic `ego_localization` ratio.*

4. **Execute Primary Time-Series Analysis** (`data/processed/time_series_summary.csv`)
   ```bash
   python scripts/04_time_series_analysis.py
   ```
   *Evaluates `Lag-1` autocorrelation against 500 shuffled surrogates, Augmented Dickey-Fuller (`ADF`) tests, Ornstein-Uhlenbeck mean-reversion estimation, and rolling volatility trends.*

5. **Run Stress Tests & Multi-Scale Resampling** (`data/processed/stress_tests_summary.csv`)
   ```bash
   python scripts/05_stress_tests.py
   ```
   *Sanitizes calendar anomalies, evaluates weekly (`W`) and monthly (`ME`) serial dependence, and tests rolling volatility via Partial Spearman correlation controlling for word count and `TTR`.*

6. **Generate Publication Figures** (`figures/`)
   ```bash
   python scripts/06_generate_plots.py
   ```
   *Outputs `fig1_barb_sanders_41yr_trajectory.png` and `fig2_multiscale_autocorrelation.png` at 300 DPI.*

---

## 🧭 7. Methodological Scope & Attribution

* **Dream-Only Compensation Boundary:** This pipeline tests whether dream trajectories self-correct *sequentially* across nights, weeks, and months. Testing cross-state compensation (whether dreams balance *waking* helplessness on a given day) requires pairing longitudinal dream logs with concurrent daily waking affect sampling.
* **Data Attribution:** All dream reports belong to their respective dreamers and researchers archived at [DreamBank.net](https://www.dreambank.net/) (Domhoff & Schneider).