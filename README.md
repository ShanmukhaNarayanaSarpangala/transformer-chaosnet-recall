<div align="center">

<!-- Full-Width Stanford Cardinal Red Banner -->
<img src="https://capsule-render.vercel.app/api?type=rect&color=8C1515&height=130&section=header&text=Transformer--ChaosNet%20Recall%20Pipeline&fontSize=34&fontColor=FFFFFF&fontAlignY=50" width="100%" alt="Transformer-ChaosNet Recall Pipeline" />

<br/>

<!-- Animated Stanford Red Typing Subtitle -->
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&pause=1000&color=8C1515&center=true&vCenter=true&width=760&lines=Multi-Day+Conceptual+Recall+Decay+in+AI-Assisted+Learning;Sentence-BERT+(384-D)+%2B+1D+Skew-Tent+Neurochaos+Dynamics;H(2)+%3D+11.89+%7C+p+%3D+0.0026+%7C+%CE%B7%C2%B2_H+%3D+0.40+(Large+Effect)" alt="Typing SVG" />

<br/>

<p>
  <img src="https://img.shields.io/badge/CONTROL%20RECALL-41.76%25-8C1515?style=for-the-badge" alt="Control Recall" />
  <img src="https://img.shields.io/badge/AI%20REFERENCE-12.77%25-FFFFFF?style=for-the-badge&labelColor=555555" alt="AI Reference Recall" />
  <img src="https://img.shields.io/badge/AI%20COLLAB-8.47%25-8C1515?style=for-the-badge&labelColor=555555" alt="AI Collaborative Recall" />
  <img src="https://img.shields.io/badge/COHORT%20SIZE-N%20%3D%2028%20(t0%20%E2%86%92%20t5)-FFFFFF?style=for-the-badge&labelColor=2E2D29" alt="Cohort Size" />
</p>

</div>

---

<img src="https://img.shields.io/badge/OVERVIEW-8C1515?style=for-the-badge" alt="Overview" />

Quantifying multi-day conceptual memory decay is critical to assessing the impact of Generative AI tools on long-term knowledge retention in higher education. This repository documents the **Transformer–ChaosNet Pipeline**, which combines **Sentence-BERT** embeddings (`all-MiniLM-L6-v2`) and **1D Skew-Tent chaotic attractor dynamics** (`q = 0.34`, `b = 0.39`, `ε = 0.001`) to model 5-day conceptual recall trajectories (`t₀ → t₅`).

Across a longitudinal study of **`N = 28`** undergraduate engineering students—stratified into unassisted **Control** (`n = 10`), passive **AI Reference** (`n = 8`), and interactive **AI Collaborative** (`n = 10`) cohorts—the pipeline extracts **Absolute Conceptual Recall (`R`)**, **Topological Trajectory Spike Scores (`TTSS`)**, and the **Chaos Entropy Index (`H_chaos`)** to capture cognitive offloading and intra-profile heterogeneity that linear, token-level metrics miss.

---

<img src="https://img.shields.io/badge/SYSTEM%20ARCHITECTURE-8C1515?style=for-the-badge" alt="System Architecture" />

1. **Multi-Day Data Acquisition (`t₀ → t₅`)**  
   Baseline conceptual summaries (`T_d0`) recorded after a 45-minute study session across three pedagogical conditions, followed by an unannounced, closed-book free-recall assessment (`T_d5`) 5 days later.
2. **Dense Semantic Representation Layer**  
   Sentence segmentation and filtering (`|s| > 8`), 384-dimensional **Sentence-BERT (`all-MiniLM-L6-v2`)** encoding, pairwise cosine similarity matrix `M` construction, and peak concept recall profile extraction (`Φ`).
3. **Absolute Conceptual Recall (`R`)**  
   Measures the percentage of baseline concepts retained at calibrated semantic equivalence thresholds (`θ_sim = 0.70`, ablated across `{0.65, 0.70, 0.75}`).
4. **1D Skew-Tent Neurochaos Engine**  
   Normalizes `Φ` (`p = 10`) into the interior stimulus domain `[0.05, 0.95]` and iterates the 1D Skew-Tent map `T_b(x)` (`q = 0.34`, `b = 0.39`, `ε = 0.001`, `N_max = 100`) to extract `TTSS` firing density and `H_chaos`.

---

<img src="https://img.shields.io/badge/BENCHMARK%20RESULTS-8C1515?style=for-the-badge" alt="Benchmark Results" />

### 1. Cohort-Level Recall & Chaos Entropy (`N = 28`, `t₀ → t₅`)

| Cohort | `n` | Mean `R` (%) | Std. Dev. (`σ_R`) | Recall Range (%) | Chaos Range (`H_chaos`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Control (Unassisted)** | 10 | **41.76** | 25.21 | 6.90 – 83.33 | 0.5636 – 0.5778 |
| **AI Reference (Passive)** | 8 | 12.77 | 18.75 | 0.00 – 50.00 | 0.5155 – 0.5729 |
| **AI Collaborative (Interactive)** | 10 | 8.47 | 7.58 | 0.00 – 24.00 | 0.5633 – 0.5747 |

### 2. Baseline Comparison & Threshold Sensitivity

| Metric / Baseline | Control (`n = 10`) | AI Ref. (`n = 8`) | AI Collab. (`n = 10`) | `H` | `p`-val | `η²_H` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BLEU-1 (%) | 55.27 ± 29.94 | 26.76 ± 7.67 | 26.96 ± 6.37 | 6.96 | 0.0308 | 0.20 |
| ROUGE-L (%) | 55.69 ± 35.60 | 15.98 ± 4.66 | 18.94 ± 6.41 | 11.45 | 0.0033 | 0.38 |
| BERTScore `F1` (%) | 88.84 ± 4.71 | 85.01 ± 1.63 | 85.33 ± 2.32 | 3.14 | 0.2078 | 0.05 |
| SBERT Mean (`φ̄`) | 0.639 ± 0.127 | 0.502 ± 0.103 | 0.473 ± 0.057 | 9.78 | 0.0075 | 0.31 |
| `R` (`θ = 0.65`) | 48.46 ± 25.69 | 18.89 ± 23.10 | 13.70 ± 11.77 | 9.77 | 0.0076 | 0.31 |
| **`R` (`θ = 0.70`)** | **41.76 ± 25.21** | **12.77 ± 18.75** | **8.47 ± 7.58** | **11.89** | **0.0026** | **0.40** |
| `R` (`θ = 0.75`) | 29.20 ± 21.30 | 7.24 ± 9.51 | 5.53 ± 5.89 | 9.64 | 0.0081 | 0.31 |
| `H_chaos` (Local) | 0.570 ± 0.005 | 0.564 ± 0.020 | 0.570 ± 0.003 | 0.04 | 0.9824 | 0.00 |
| `H_chaos` (Global) | 0.564 ± 0.020 | 0.571 ± 0.002 | 0.571 ± 0.001 | 0.02 | 0.9896 | 0.00 |

---

<img src="https://img.shields.io/badge/KEY%20FINDINGS-8C1515?style=for-the-badge" alt="Key Findings" />

- **Statistically Significant Retention Gap:** Kruskal–Wallis confirms a large cohort effect (**`H(2) = 11.89`**, **`p = 0.0026`**, **`η²_H = 0.40`**). Post-hoc Bonferroni-corrected Mann–Whitney `U` tests show Control outperforms both AI Reference (**`p_adj = 0.0327`**) and AI Collaborative (**`p_adj = 0.0045`**), with no significant difference between the two AI conditions (`p_adj > 0.05`).
- **Overcoming Embedding Anisotropy:** Document-level BERTScore `F1` compresses all three cohorts into `85.01%–88.84%` (`p = 0.2078`), masking real forgetting. Sentence-level thresholded recall (`R`) cleanly separates cohorts across `θ ∈ {0.65, 0.70, 0.75}` (`p < 0.01`).
- **SDIC Anomaly Detection (`H_chaos`):** While 27 of 28 samples cluster tightly around `H_chaos ∈ [0.5633, 0.5778]`, `Sample24` (`R = 50.00%`) drops sharply to **`H_chaos = 0.5155`** (`ΔH ≈ -0.055`), exposing a bimodal, selective-copy recall profile (`φ_i > 0.85` vs. `φ_i < 0.35`) invisible to average scalar recall.
