# Graph-Informed In-Context Learning with CWE-Aware Retrieval: A First-Step Study

**Ahmad Mustafa**  
21 August 2026

This note is **not** a rewrite of the companion study on explanation stability under project shift. It is a scoped add-on on the **same locked PrimeVul holdout**: same `SPLIT_SEED=2026`, same 80/20 split, same instance IDs (`row_key` / `func_hash`) as that paper’s linux and php-src holdout tables. We extract tree-sitter AST/CFG features, retrieve CWE text, and test whether an LLM is more accurate with that context than with code alone. The finding is negative on the retrieval question. If retrieval does not help on a clean 100-function slice, the next study should not start by scaling a pipeline that assumes it does.

---

## 1. Why this experiment

Graph features and CWE-aware retrieval are often proposed as a way to give LLMs structured context for vulnerability detection. Before scaling that idea (real CFG/DFG, multi-label CWE, localization), a prior question is cheaper to answer: **does graph context plus retrieved CWE text actually change an LLM’s binary decision on real C/C++ functions, relative to a no-context baseline and relative to the ML/DL models already trained on these IDs?**

If retrieval does not help on a clean 100-function slice, the next study should not start by scaling a pipeline that assumes it does.

The companion study trained TF-IDF + Random Forest and CodeBERT on nine PrimeVul C/C++ projects (1:10 vuln:benign, 80/20 holdout, five seeds, `SPLIT_SEED=2026`). Mean within-project MCC was 0.189 (ML) and 0.169 (DL); cross-project MCC collapsed to 0.005 and 0.050. This add-on reuses the **linux** and **php-src** holdouts from that pickle. It does not retrain those models and does not invent new ML/DL baselines.

---

## 2. Data and protocol

**Projects.** linux and php-src — the companion paper’s stronger within-project pair.

**Sample (Phase A).** From the locked holdout, seed 2026 drew 246 functions: linux 80 vulnerable + 80 benign, php-src 43 + 43 (php-src holdout has only 43 vulns). Gold labels and gold CWEs were stored for evaluation and **never** placed in prompts.

**Phase A — AST/CFG.** tree-sitter C/C++ parse; node counts, cyclomatic complexity, max nesting, and an AST-approximated CFG edge count. This is **not** LLVM or Joern. All 246 functions parsed (`parse_ok = 1`). Mean cyclomatic was 7.7 on linux and 22.6 on php-src; php-src macros inflate CFG-like counts. A 10-function hand-check matched the extracted features (e.g. `linux:1012`, CWE-264, cyclomatic 9).

**Phase B — retrieval + LLM.** MITRE CWE catalog (`cwec_latest.xml`) embedded with `all-MiniLM-L6-v2`. Each function retrieved the top-5 CWEs by embedding similarity (no gold CWE in the query). Groq `openai/gpt-oss-20b`, temperature 0, was called **twice** per function:

1. **Baseline:** code only (truncated at 6,000 characters).
2. **Retrieval:** code + AST/CFG feature block + top-5 CWE name/description text.

Output required JSON `{vulnerable, cwe, confidence, rationale}`. We stopped at **100 complete pairs** (both calls parseable). 105 further attempts were parse failures (reasoning without a usable `vulnerable` field) and are excluded. The 100 are linux-heavy: 85 linux (33 vuln / 52 benign) and 15 php-src (10 / 5). Prevalence on the 100 is 43% vulnerable — denser than the companion 1:10 holdout. MCC is the headline metric for that reason.

**Phase C — same IDs.** Each of the 100 `row_key`s was joined to the companion within-project ML and DL records (`func_hash` as a string; 100/100 match, five seeds). Paper models are reported as the mean of per-seed MCC/F1 on these IDs, and as a majority vote. That is a **subset score**, not a replacement for the paper’s full-holdout means.

---

## 3. Results

**Table 1.** Binary vulnerability detection on the 100 complete functions.

| Method | n | MCC | F1 | Prec. | Rec. | Acc. |
|---|---:|---:|---:|---:|---:|---:|
| LLM baseline (code only) | 100 | **0.357** | **0.575** | 0.700 | 0.488 | 0.690 |
| LLM + CWE retrieval | 100 | 0.268 | 0.507 | 0.643 | 0.419 | 0.650 |
| Paper ML (TF-IDF+RF), 5-seed mean | 100 | 0.240 | 0.178 | 1.000 | 0.098 | 0.612 |
| Paper ML, majority vote | 100 | 0.264 | 0.208 | 1.000 | 0.116 | 0.620 |
| Paper DL (CodeBERT), 5-seed mean | 100 | **0.596** | **0.682** | 0.958 | 0.530 | 0.788 |
| Paper DL, majority vote | 100 | 0.600 | 0.687 | 0.958 | 0.535 | 0.790 |

Retrieval **did not improve** the LLM. Baseline MCC 0.357 vs retrieval 0.268. The two LLM conditions agreed on 76/100. Retrieval corrected 10 baseline errors and broke 14 previously correct answers (net −4). An exact McNemar test on those 24 discordant pairs gives *p* = 0.54. We cannot claim retrieval significantly *hurts*; we also cannot claim it helps. The ablation is why the baseline was run at all.

On linux only (n = 85, the only slice large enough to read): baseline MCC 0.439, retrieval 0.358, paper ML majority 0.240, paper DL majority 0.710. Same ranking. php-src is n = 15 and is too small for a project-level claim; per-project LLM scores for that slice are in the Phase C artifacts, not here.[^php]

Paper DL is the strongest detector on this slice. Paper ML is conservative: majority vote yields 5 true positives and 0 false positives (recall 0.12). The LLM sits between them on MCC. These paper numbers are **not** the companion paper’s 0.189 / 0.169 — those are means over full holdouts and a 1:10 prior. CodeBERT looking strong here is consistent with a linux-heavy, within-project, higher-prevalence slice.

---

## 4. What this does not show

- **Not a Joern/LLVM graph.** CFG edges are tree-sitter control-structure counts. DFG was not extracted. This note does not treat the approximation as a full program-analysis graph.
- **Not multi-label CWE or localization.** The LLM emitted a CWE string, but the official comparison is binary `vulnerable`. Gold CWE was never in the prompt and is not scored as the main table.
- **Not 246 functions.** 100 complete pairs, 105 parse failures discarded. Parse success can favor shorter, cleaner functions.
- **Not balanced across projects.** 85 / 15. php-src failed to parse more often near the end of the run.
- **Not a new SOTA.** One mid-size open-weights model, one embedding catalog, two projects, n = 100.
- **Closed API.** `gpt-oss-20b` via Groq, 21 August 2026. Predictions are saved; the call is not bit-reproducible.

---

## 5. What to do next

The negative retrieval result changes the **order** of follow-up work. The next study should not start by scaling CWE-text retrieval.

**Keep the IDs, fix the representation.** Stay on the same linux / php-src holdout keys so every new run is comparable to Table 1. Replace the tree-sitter CFG approximation with Joern (or equivalent) CFG **and** DFG. Re-hand-check 10 functions against Phase A. If Joern graphs disagree with the approximation on php-src macros, that is a finding, not a nuisance.

**Make the LLM output reliable.** Structured JSON (constrained decoding) so parse-fail is rare. Re-run the **same** baseline vs retrieval ablation on the same 100 IDs, then on the remaining 146. If *catalog-text* retrieval still does not help with a real graph and a parseable model, stop treating that form of CWE-aware in-context learning as the default architecture — a second null on definitions-in-the-prompt would not rule out the other retrieval variants below (similar labeled functions, DFG/CFG neighbors, CWE examples).

**Change what is retrieved.** Catalog-text retrieval (this note) is a weak test: the model already knows CWE names. Try (i) retrieving *similar labeled functions* (not CWE blurbs), (ii) retrieving DFG/CFG neighbors, (iii) retrieving CWE **examples** from MITRE rather than definitions. Each variant keeps the no-context baseline.

**Then, and only then, widen the task.** Multi-label CWE on gold-vulnerable functions, and a localization span or line set, with subset accuracy / macro-F1 for CWE and an overlap metric for lines. Do not hide a weak binary ablation inside a flashier multi-label table.

**What not to do next.** Dropping the no-context baseline to save calls; mixing two LLM families in one ablation table; reporting php-src (n = 15) as a second project result.

---

## 6. Artifacts

| Phase | Path |
|---|---|
| A sample + features | `results/output/phaseA/phaseA_sample.csv`, `phaseA_features.csv` |
| B retrieval + predictions | `results/output/phaseb/phaseB_retrieval_topk.csv`, `phaseB_llm_predictions.csv` |
| C metrics + the 100 IDs | `results/output/phaseC/phaseC_metrics.csv`, `phaseC_llm100.csv`, `phaseC_summary.json` |
| Companion models | `results/ML/ml_records.parquet`, `results/DL/dl_records.parquet` |

Code: `notebooks/phaseA_ast_cfg_extraction.ipynb`, `notebooks/phaseB_cwe_retrieval_groq.ipynb`, `results/output/phaseC/run_phaseC.py`.

---

## 7. One-sentence takeaway

On 100 PrimeVul holdout functions, an LLM with CWE-retrieved context and tree-sitter AST/CFG hints did **not** beat the same LLM with code only; CodeBERT on these IDs still led. Follow-up work should replace the graph approximation and re-test that ablation, not assume retrieval-augmented in-context learning is already the right stack.

[^php]: Phase C `phaseC_metrics.csv`: LLM baseline MCC −0.10 and retrieval MCC −0.21 on the 15 php-src rows (10 vuln / 5 benign). Do not quote these as a project result.
