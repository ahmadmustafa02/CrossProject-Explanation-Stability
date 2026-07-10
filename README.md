<div align="center">

# Cross-Project Explanation Stability for AI-Based Vulnerability Detection

**A paradigm-blind empirical study of how ML and DL vulnerability detectors behave when explanations travel across software projects.**

[![Dataset: PrimeVul](https://img.shields.io/badge/Dataset-PrimeVul-2ea44f?style=flat-square)](https://github.com/DLVulDet/PrimeVul)
[![Projects: 9](https://img.shields.io/badge/Projects-9-blue?style=flat-square)](#evaluated-projects)
[![Paradigms: ML + DL](https://img.shields.io/badge/Paradigms-ML%20%2B%20DL-orange?style=flat-square)](#paradigms)
[![Status: Complete](https://img.shields.io/badge/Status-Experiments%20Complete-success?style=flat-square)](#key-findings)

*IEEE Access research artifact — reproducible pipeline, publication-ready tables & figures*

</div>

---

## Overview

When vulnerability detectors are deployed on code from a **different project** than the one they were trained on, both **prediction quality** and **explanation faithfulness** can break down. This repository contains the full experimental pipeline, results, and paper artifacts for a systematic cross-project study on the [PrimeVul](https://github.com/DLVulDet/PrimeVul) dataset.

We compare two paradigms under identical evaluation conditions:

| Paradigm | Model | Explanation Method |
|----------|-------|--------------------|
| **ML** | Random Forest on TF-IDF features | Shared occlusion explainer (line masking) |
| **DL** | Fine-tuned CodeBERT | Shared occlusion explainer (token masking) |

Every paradigm implements the same `BaseVulnDetector` contract. The occlusion algorithm is written **once** in `pipeline_core.py` and reused unchanged — ensuring that stability differences reflect paradigm behavior, not measurement inconsistency.

> **Scope note:** An LLM paradigm (frozen model + retrieval) is architected but **deferred** to future work. All reported results are ML vs. DL.

---

## Key Findings

### 1. Cross-project shift hurts performance far more than it hurts explanation stability

| Setting | ML mean MCC | DL mean MCC |
|---------|-------------|-------------|
| **Within-project** | 0.189 | 0.169 |
| **Cross-project** | 0.005 | 0.050 |

Performance collapses under domain shift. Explanation stability also drops — but **not as sharply** as predictive performance.

**H1 (stability degrades faster than performance):** **Not supported** for either paradigm after Holm–Bonferroni correction. Performance degradation consistently exceeds stability degradation.

### 2. ML and DL produce measurably different explanation stability

| Metric | ML | DL | Significant? |
|--------|----|----|--------------|
| Mean top-5 Jaccard | 0.400 | 0.387 | Yes (p<sub>corr</sub> = 4.5×10⁻⁵) |
| Mean Spearman ρ | 0.386 | 0.416 | Yes (p<sub>corr</sub> ≈ 0) |

**H2 (ML vs. DL stability):** **Supported** — paradigms differ, though effect sizes are modest (A₁₂ ≈ 0.49 for Jaccard, ≈ 0.44 for Spearman).

### 3. Explanation stability does not track project vocabulary distance

**H3 (stability correlates with inter-project distance):** **Not supported** for either ML or DL (|ρ| < 0.13, p > 0.45).

### 4. DL's performance edge does not reliably translate to explanation stability

**H4 (exploratory):** Across the 9 projects, DL achieves higher within-project MCC on 3 projects but higher explanation stability on 7 — the two advantages are **not aligned** (ρ = 0.45, p = 0.22).

### 5. Prediction agreement gate passed

Before any explanation comparison, instances where paradigms disagreed on `y_pred` were screened. **95.3%** prediction agreement across compared records (threshold: 80%) — explanation disagreement is interpretable, not confounded by prediction disagreement.

---

## Evaluated Projects

Nine C/C++ projects from PrimeVul, locked before experiments began:

```
linux · ImageMagick · Chrome · tensorflow · php-src · qemu · openssl · vim · tcpdump
```

Inter-project vocabulary distance (Jaccard on token sets) ranges from ~0.69 (linux↔qemu) to ~0.88 (linux↔tcpdump), captured in `artifacts/project_distance_matrix.csv`.

---

## Research Design

### Two evaluation axes

```mermaid
flowchart LR
    subgraph Axis1["Axis 1 — Performance"]
        A1["Within-project MCC / F1 / AUC"]
        A2["Cross-project MCC / F1 / AUC"]
    end
    subgraph Axis2["Axis 2 — Stability"]
        B1["Within-project top-k Jaccard"]
        B2["Cross-project top-k Jaccard"]
        B3["Spearman / Kendall diagnostics"]
    end
    Axis1 --> H1["H1: stability vs. performance drop"]
    Axis2 --> H2["H2: ML vs. DL stability"]
    Axis2 --> H3["H3: distance correlation"]
    Axis1 --> H4["H4: performance–stability alignment"]
```

### Hypotheses (pre-registered primary tests)

| ID | Hypothesis | Result |
|----|-----------|--------|
| **H1** | Explanation stability degrades *more* than predictive performance under cross-project shift | Not supported |
| **H2** | ML and DL produce different explanation stability | **Supported** |
| **H3** | Lower inter-project distance → higher cross-project stability | Not supported |
| **H4** *(exploratory)* | DL's performance advantage implies explanation stability advantage | Inconclusive |

Primary comparisons (H1, H2) are corrected with **Holm–Bonferroni** at α = 0.05. Effect sizes reported as **Vargha–Delaney A₁₂**.

### Occlusion-based explanations (paradigm-blind)

All importance vectors are produced by a single `OcclusionExplainer`:

1. Predict on the original function
2. Mask one source line at a time (paradigm-specific masking)
3. Measure score delta (logit-preferred, probability fallback)
4. Rank lines by absolute importance

**Masking strategies** were chosen empirically per paradigm:

| Paradigm | Locked strategy | Rationale |
|----------|----------------|-----------|
| ML | `NEUTRAL_LINE` (`;`) | Pure feature removal — no spurious in-vocabulary tokens |
| DL | `SPECIAL_TOKEN` (`<mask>`) | In-distribution for CodeBERT's MLM pretraining objective |

### Leave-one-project-out (LOPO) evaluation

For each **source project** *p* and **seed** *s*:

- Train / fine-tune on *p*'s training split (5 seeds)
- Evaluate on every **target project** *t*:
  - *t = p* → full holdout set (performance axis)
  - *t ≠ p* → fixed explanation subsample (stability axis)

This yields a complete 9×9 cross-project matrix per paradigm, with 5 stochastic seeds per source project.

---

## Results at a Glance

### Within-project performance (Axis 1)

| Project | ML MCC | DL MCC |
|---------|--------|--------|
| linux | 0.190 | **0.634** |
| ImageMagick | 0.197 | 0.190 |
| Chrome | 0.017 | 0.026 |
| tensorflow | 0.328 | 0.232 |
| php-src | **0.335** | 0.245 |
| qemu | 0.183 | 0.000 |
| openssl | 0.267 | 0.066 |
| vim | 0.103 | 0.132 |
| tcpdump | 0.082 | 0.000 |

Full table: [`docs/tables/table1_axis1_within_project_performance.csv`](docs/tables/table1_axis1_within_project_performance.csv)

### Explanation stability summary (Axis 2)

| Paradigm | Within mean Jaccard | Cross mean Jaccard |
|----------|--------------------|--------------------|
| ML | 0.449 | 0.222 |
| DL | 0.425 | 0.262 |

Full 9×9 matrix: [`results/axis2_table.csv`](results/axis2_table.csv)

### Figures

| Figure | Description |
|--------|-------------|
| ![Within vs. cross MCC](docs/figures/fig1_within_vs_cross_mcc.png) | Performance collapse under cross-project shift |
| ![H1 scatter](docs/figures/fig2_h1_scatter.png) | Stability drop vs. performance drop per project pair |
| ![H2 distributions](docs/figures/fig3_h2_stability_distributions.png) | ML vs. DL stability distributions |
| ![Seed variability](docs/figures/fig4_seed_variability_flagged_projects.png) | Seed-level variability in flagged projects |

All figures also available as publication-quality PNGs in [`docs/figures/`](docs/figures/).

---

## Repository Structure

```
CrossProject-Explanation-Stability/
│
├── pipeline_core.py              # Shared core: data model, occlusion, metrics, stats, runner
│
├── artifacts/
│   ├── phase4a2_artifacts.pkl  # Locked train/holdout splits, subsamples, exemplar pools
│   └── project_distance_matrix.csv
│
├── notebooks/                    # Reproducible experiment pipeline (run in order)
│   ├── 01_Phase4A1_DatasetVerification.ipynb
│   ├── 02_Phase4A2_ProjectSplitConstruction.ipynb
│   ├── pipeline_core_4B1.ipynb          # Generates pipeline_core.py
│   ├── pipelineml4b2.ipynb              # ML paradigm (Random Forest + TF-IDF)
│   ├── Thepipeline_dl_4B3.ipynb         # DL paradigm (CodeBERT)
│   ├── new_pipeline_4B5_stability.ipynb # Hypothesis testing & statistical analysis
│   └── phase4b6_tables_and_figures.ipynb # Publication tables & figures
│
├── results/
│   ├── ML/                       # ml_records.parquet, calibration, masking decision
│   ├── DL/                       # dl_records.parquet, calibration, masking decision
│   ├── axis1_table.csv           # Within-project performance
│   ├── axis2_table.csv           # Cross-project stability matrix
│   ├── agreement_report.json     # Prediction-agreement gate
│   ├── ground_truth_report.json  # Line-level GT availability (unavailable on PrimeVul)
│   └── results_summary (1).json  # All hypothesis test outcomes
│
├── docs/
│   ├── architecture/             # Pipeline design docs & diagrams
│   ├── figures/                  # Paper-ready figures
│   ├── tables/                   # Paper-ready tables (CSV)
│   └── methodology/              # Experiment logs & methodology notes
│
└── paper/
    └── IEEE_Access_LaTeX_template__4_ (1).pdf
```

---

## Architecture

The pipeline follows five design principles (see [`docs/architecture/pipeline_core_architecture.md`](docs/architecture/pipeline_core_architecture.md)):

1. **Occlusion written once** — `OcclusionExplainer` in `pipeline_core.py`
2. **Paradigm-specific only where necessary** — `predict()`, `mask_line()`, `prepare()`
3. **Everything downstream is paradigm-blind** — metrics, tests, and gates operate on `StandardizedRecord`
4. **Extensible** — adding a 4th paradigm requires one detector class + one notebook
5. **Ground-truth metrics gated by detection** — not assumed from column presence

```mermaid
classDiagram
    class BaseVulnDetector {
        <<abstract>>
        +prepare(train_instances)
        +predict(instance) PredictionResult
        +mask_line(instance, line_idx, strategy) Instance
        +native_explain(instance) NativeExplanation
    }
    class MLDetector {
        Random Forest + TF-IDF
        NEUTRAL_LINE masking
    }
    class DLDetector {
        Fine-tuned CodeBERT
        SPECIAL_TOKEN masking
    }
    class OcclusionExplainer {
        +explain(model, instance, strategy) ImportanceVector
    }
    class EvaluationRunner {
        +run_paradigm(detector_cls, paradigm_name) StandardizedRecord[]
    }

    BaseVulnDetector <|-- MLDetector
    BaseVulnDetector <|-- DLDetector
    EvaluationRunner --> BaseVulnDetector
    EvaluationRunner --> OcclusionExplainer
```

<p align="center">
  <img src="docs/architecture/evaluation_pipeline_flow.png" alt="Evaluation pipeline flow" width="700"/>
  <br/>
  <em>End-to-end evaluation flow from artifacts to hypothesis tests</em>
</p>

---

## Reproducing the Experiments

### Prerequisites

- Python 3.10+
- CPU sufficient for ML; **GPU required** for DL (CodeBERT fine-tuning)
- `phase4a2_artifacts.pkl` in `artifacts/` (included in this repo)

### Core dependencies

```
numpy  pandas  scipy  scikit-learn
torch  transformers    # DL only
matplotlib              # figures only
```

### Pipeline execution order

| Step | Notebook | Output |
|------|----------|--------|
| 1 | `01_Phase4A1_DatasetVerification.ipynb` | Verified PrimeVul data |
| 2 | `02_Phase4A2_ProjectSplitConstruction.ipynb` | `phase4a2_artifacts.pkl` |
| 3 | `pipeline_core_4B1.ipynb` | `pipeline_core.py`, `ground_truth_report.json` |
| 4 | `pipelineml4b2.ipynb` | `results/ML/ml_records.parquet` |
| 5 | `Thepipeline_dl_4B3.ipynb` | `results/DL/dl_records.parquet` |
| 6 | `new_pipeline_4B5_stability.ipynb` | `axis1_table.csv`, `axis2_table.csv`, `results_summary.json` |
| 7 | `phase4b6_tables_and_figures.ipynb` | `docs/tables/`, `docs/figures/` |

> **Runtime note:** The DL production run (Step 5) is GPU-intensive and was executed with checkpointing per source project. ML and analysis steps are substantially faster.

### Regenerating `pipeline_core.py`

`pipeline_core.py` is auto-generated from `pipeline_core_4B1.ipynb` (Section 11). Do not edit it by hand — regenerate from the notebook to preserve the contract.

---

## Statistical Methods

| Method | Usage |
|--------|-------|
| **Top-k Jaccard** | Primary stability metric (k = 5) |
| **Permutation chance baseline** | Every stability value reported against a null |
| **Wilcoxon signed-rank** | Paired comparisons (H1, H2) |
| **Spearman ρ** | Project-distance correlation (H3) |
| **Vargha–Delaney A₁₂** | Effect size for all pairwise tests |
| **Holm–Bonferroni** | Multiple-comparison correction for H1 + H2 |
| **Prediction-agreement gate** | Mandatory prerequisite before explanation comparison |

---

## Limitations

- **No line-level ground truth** on this PrimeVul release — faithfulness metrics requiring vulnerable-line annotations (Top-N accuracy, IFA, R@20%LOC) could not be computed. Only model-agnostic infidelity was available.
- **LLM paradigm deferred** — architecture is ready (`LLMDetector` + `LLMBackend` abstraction) but not evaluated.
- **Cross-project performance** evaluated on full holdouts; **cross-project explanations** evaluated on fixed subsamples (cost control, locked in Phase 4A.2).
- **Seed semantics differ across paradigms** — ML seeds control bootstrap/feature subsampling; DL seeds control weight initialization and data shuffling. Documented explicitly, not treated as equivalent.

---

## Citation

If you use this work, please cite:

```bibtex
@article{crossproject_explanation_stability_2026,
  title   = {Cross-Project Explanation Stability for AI-Based Vulnerability Detection},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Code and artifacts: \url{https://github.com/ahmadmustafa02/CrossProject-Explanation-Stability}}
}
```

---

## Acknowledgments

- Dataset: [PrimeVul](https://github.com/DLVulDet/PrimeVul) (DLVulDet)
- DL backbone: [CodeBERT](https://huggingface.co/microsoft/codebert-base) (Microsoft)
- Evaluation framework: custom `pipeline_core.py` with paradigm-blind occlusion explanations

---

<div align="center">

**Built for reproducible, pre-registered cross-project XAI evaluation in software security research.**

[Results Summary](results/results_summary%20(1).json) · [Architecture Spec](docs/architecture/pipeline_core_architecture.md) · [Paper Tables](docs/tables/) · [Paper Figures](docs/figures/)

</div>
