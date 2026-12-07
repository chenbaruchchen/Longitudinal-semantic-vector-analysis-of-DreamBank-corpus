# Compensatory Oscillation or Continuity Inertia? A Longitudinal Semantic Vector Analysis of 9,627 Dream Reports

## Abstract
**Background:** Analytical psychology (Jung) proposes that dreams serve a homeostatic, compensatory function—balancing conscious one-sidedness through corrective unconscious imagery—and that psychological maturation (individuation) dampens extreme psychic oscillations over the lifespan. Conversely, cognitive continuity theories suggest that dream content mirrors persistent waking emotional climates rather than oscillating between extremes.  
**Methods:** We extracted and cleaned 9,627 longitudinal dream reports across six extended series from DreamBank (including multi-decade records up to 48.3 years). Using local dense vector embeddings (`BAAI/bge-large-en-v1.5`), we constructed a normalized differential semantic axis measuring **Agency vs. Helplessness** (`Concept Activation Vector`), residualized against report length and lexical diversity, alongside a syntactic proxy for **Ego Localization vs. Projection**. We evaluated short-term sequential dynamics (`Lag-1` autocorrelation vs. permutation surrogates), stationarity (Augmented Dickey-Fuller), multi-scale temporal aggregation (weekly and monthly), and longitudinal volatility trends (Partial Spearman correlation).  
**Results:** Across all series, dream trajectories were strictly stationary ($p < 0.0001$), confirming bounded long-term equilibrium without unbounded drift. However, sequential analyses revealed no evidence of negative compensatory oscillation at the dream-to-dream, weekly, or monthly levels. Instead, multi-scale aggregation uncovered substantial positive autocorrelation (**continuity inertia**) at weekly ($r = +0.20$ to $+0.25$) and monthly ($r = +0.28$ to $+0.50$, $p < 0.001$) resolutions in major multi-decade cohorts. Furthermore, controlling for report length and lexical diversity reversed apparent volatility declines in key cohorts (e.g., Izzy shifting from $\rho = -0.39$ to $\rho = +0.30$), refuting universal age-related oscillation damping.  
**Conclusions:** Within longitudinal dream text alone, psychological agency behaves as a bounded stationary system governed by multi-month continuity inertia rather than a corrective compensatory pendulum. These findings delineate the boundary conditions of computational dream modeling and highlight the necessity of pairing dream series with concurrent waking-state logs to test cross-state compensation.

---

## 1. Introduction
A central theoretical divide in dream science concerns the temporal regulation of affective and agentic states across long time horizons. In Carl Jung’s analytical psychology, the psyche operates as a self-regulating system governed by **compensation**: when conscious attitudes become overly rigid or one-sided, dreams introduce counterbalancing motifs—such as confronting shadow threats or enacting compensatory mastery—to restore psychic equilibrium. Over decades of adult development (**individuation**), this homeostatic process is theorized to integrate projected shadow elements into the ego, gradually dampening the amplitude of psychic swings.

In contrast, the **Continuity Hypothesis** in cognitive dream research posits that dream narratives reflect and extend waking concerns, emotional baselines, and cognitive schemas. Under a continuity model, prolonged waking stressors or periods of empowerment should generate persistent, positively autocorrelated waves in dream content rather than rapid corrective reversals.

Until recently, testing these competing dynamical models across decades was constrained by the labor intensity of manual content coding (e.g., Hall/Van de Castle scales). Advances in contextual language representations allow texts to be mapped into continuous high-dimensional semantic spaces (`Conceptual Spaces`), enabling the quantification of latent psychological constructs across thousands of dated dream reports. In this study, we formalize Jungian compensation and cognitive continuity as competing time-series hypotheses and test them across 9,627 longitudinal dream reports spanning up to four decades.

---

## 2. Methods

### 2.1 Dataset and Preprocessing
We retrieved six longitudinal dream series from the DreamBank repository: **Barb Sanders** (`N = 2,895`, 1960–1997), **Barb Sanders 2** (`N = 1,120`, 1997–2001; also analyzed as a unified 41.4-year series `Barb_Sanders_FULL`, `N = 4,015`), **Emma** (`N = 1,142`, 1949–1997, 48.3 years), **Izzy** (`N = 3,931`, 2003–2016, 13.7 years), **Merri** (`N = 314`, 1999–2000, 1.0 year), and **Natural Scientist** (`N = 225`).  
Preprocessing removed bracketed waking commentary and researcher codes (`[...]`), stripped trailing word-count metadata, filtered reports shorter than 25 words to ensure semantic stability, and sanitized anomalous header date codes (removing 703 non-calendar index artifacts). For each report, we computed word count and Type-Token Ratio (`TTR`) as linguistic covariates.

### 2.2 Semantic Axis Construction and Projection Control
To operationalize the psychological dimension of **Agency vs. Helplessness**, we encoded all reports using the pre-trained transformer embedding model `BAAI/bge-large-en-v1.5` (1,024 dimensions). We defined five prototype anchor statements representing active mastery, decisiveness, and self-efficacy (`Agency Centroid`) and five prototype anchor statements representing paralysis, threat, and powerlessness (`Helplessness Centroid`). Subtracting the normalized centroids yielded a unit differential axis vector:
$$\vec{v}_{\text{axis}} = \frac{\vec{c}_{\text{agency}} - \vec{c}_{\text{helplessness}}}{\|\vec{c}_{\text{agency}} - \vec{c}_{\text{helplessness}}\|_2}$$
Each dream vector was projected onto $\vec{v}_{\text{axis}}$ via cosine similarity, standardized within each dreamer (`Z-score`) to remove individual stylistic baselines, and residualized against log word count via linear regression (`z_axis_clean`).  
To account for Jungian **projection** (where agency is attributed to external figures such as mentors or animus figures rather than the dream ego), we additionally computed an **Ego Localization Ratio**, defined as the proportion of first-person singular pronouns (`I, me, my, myself, mine`) relative to all first- and third-person animate pronouns (`he, she, they`, etc.).

### 2.3 Time-Series and Stress-Test Protocol
We evaluated four quantitative predictions across each series:
1. **Short-Term Compensation vs. Inertia:** `Lag-1` autocorrelation of `z_axis_clean`, benchmarked against 500 randomly permuted surrogate series (`Z vs. Shuffle`).
2. **Homeostatic Boundedness:** Augmented Dickey-Fuller (`ADF`) stationarity testing and discrete Ornstein-Uhlenbeck mean-reversion estimation.
3. **Multi-Scale Aggregation:** Resampling reports into calendar weeks (`W`) and months (`ME`) to filter single-night noise and test for macro-level compensatory reversals.
4. **Longitudinal Amplitude Damping (Individuation):** Spearman rank correlation of rolling volatility (`window = 30–100 dreams`) over time, followed by **Partial Spearman Correlation** controlling for rolling word count and `TTR`.

---

## 3. Results

### 3.1 Baseline Threat Bias and Ego Centrality
Prior to within-subject standardization, five of the six series exhibited a negative raw baseline on the Agency–Helplessness axis (ranging from `-0.0237` in Emma to `-0.0504` in Merri, with Natural Scientist at `+0.0013`), consistent with evolutionary threat-simulation baselines in dream content. Ego Localization was elevated symmetrically at both extremes of the psychological axis (`0.687` for high agency $Z > +1.5$ and `0.687` for high helplessness $Z < -1.5$) compared to neutral dreams (`0.659` for $|Z| \le 0.5$), indicating that the dream ego moves to center stage during intense agentic or threatening episodes.

### 3.2 Stationarity and Dream-to-Dream Dynamics
Augmented Dickey-Fuller tests confirmed strict stationarity across every series ($p < 0.0001$), demonstrating that longitudinal dream trajectories remain bounded around a stable personal equilibrium without long-term random-walk drift. However, dream-to-dream `Lag-1` autocorrelations were never significantly negative. Instead, they were weakly positive in `Barb_Sanders` ($r = +0.0716$, $Z = +3.99$ vs. shuffled surrogates) and `Natural_Scientist` ($r = +0.1348$, $Z = +2.12$), and indistinguishable from white noise in `Emma` ($Z = +0.20$), `Izzy` ($Z = +1.49$), and `Merri` ($Z = -0.55$).

### 3.3 Multi-Scale Aggregation Reveals Macro Continuity Inertia
Aggregating dream scores into weekly and monthly bins amplified positive serial dependence rather than revealing negative compensation:
* **Barb_Sanders_FULL (41.4 years):** `Lag-1` rose from $+0.0586$ (dream level) to $+0.2032$ ($p < 0.0001$, 760 weeks) and **$+0.4904$** ($p < 0.0001$, 244 months).
* **Izzy (13.7 years):** `Lag-1` rose from $+0.0236$ (dream level) to $+0.2342$ ($p < 0.0001$, 614 weeks) and **$+0.2790$** ($p = 0.0003$, 165 months).
* **Emma (48.3 years):** `Lag-1` remained near zero across both weekly ($r = +0.0099$, $p = 0.84$) and monthly ($r = +0.0174$, $p = 0.82$) scales.

### 3.4 Stress-Testing Amplitude Damping (Individuation)
Uncorrected rolling volatility suggested strong amplitude damping over time in `Emma` ($\rho = -0.5880$, $p < 0.0001$), `Izzy` ($\rho = -0.3929$, $p < 0.0001$), and `Natural_Scientist` ($\rho = -0.5618$, $p < 0.0001$). However, Partial Spearman correlations controlling for rolling report length and `TTR` reversed this pattern in most cohorts:
* **Izzy:** Inverted from $\rho = -0.3929$ to **$\rho = +0.2982$** ($p < 0.0001$), showing that apparent calming was an artifact of changing report length, while true semantic volatility increased from adolescence into young adulthood.
* **Barb_Sanders_FULL:** Increased from $\rho = +0.0583$ to **$\rho = +0.1887$** ($p < 0.0001$).
* **Merri:** Inverted from $\rho = -0.0849$ to **$\rho = +0.2355$** ($p = 0.0001$).
* **Emma and Natural_Scientist:** Retained significant negative trends after covariate control ($\rho = -0.1994$, $p < 0.0001$ and $\rho = -0.5874$, $p < 0.0001$, respectively).

---

## 4. Discussion
Our findings provide a rigorous empirical test of competing dynamical models of dream regulation across multi-decade human records:

1. **Bounded Equilibrium Without Internal Pendulum Swings:** While dream series remain strictly stationary around a personal baseline over decades, they do not self-correct through negative autocorrelation. A month marked by helplessness in dreams is substantially more likely to be followed by another month of helplessness ($r$ up to $0.50$) than by a compensatory surge of mastery.
2. **Support for Macro-Level Cognitive Continuity:** The sharp increase in `Lag-1` correlation from single dreams to monthly averages aligns closely with the **Continuity Hypothesis**. Single dreams carry substantial nightly narrative variance; when averaged over weeks or months, a persistent signal emerges that tracks prolonged life phases and waking emotional climates.
3. **Individual Differences Rather Than Universal Damping:** Controlling for linguistic covariates exposed a critical methodological trap in longitudinal NLP: changes in report length can mimic psychological stabilization. Once controlled, emotional-agentic volatility increased over time in three of the four dated cohorts, indicating that Jungian individuation is not an automatic chronological trend visible in dream volatility alone.

### Limitations and Future Directions
A primary theoretical boundary of this study is the **absence of concurrent waking-state logs**. In Jungian theory, compensation operates *between* waking consciousness and the dream—not strictly between consecutive dreams. If an individual experiences prolonged waking helplessness over several months, dreams might still provide relative compensatory relief compared to waking reality while appearing negatively shifted relative to the dreamer’s multi-decade mean. Future studies combining daily waking affect/agency sampling with longitudinal dream embeddings can directly test cross-state compensation.