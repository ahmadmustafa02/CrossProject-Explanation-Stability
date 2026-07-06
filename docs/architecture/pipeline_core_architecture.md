# `pipeline_core.py` — Architecture Specification (Phase 4B.1)

**Status:** design document for review. No implementation yet. This is the contract every
paradigm-specific notebook (4B.2 ML, 4B.3 DL, 4B.4 LLM) will be built against.

## Design principles

1. **The occlusion algorithm is written once.** Every paradigm implements two primitives
   (`predict()`, `mask_line()`); the masking-and-measuring loop itself lives in a single shared
   `OcclusionExplainer`, not duplicated per paradigm.
2. **The LLM backend is decoupled from the LLM detection logic.** `LLMDetector` implements the
   `BaseVulnDetector` contract; it delegates actual generation to an injected `LLMBackend`. The
   backend (API vs. local) can be swapped with no change to `LLMDetector`, the evaluation runner,
   or any metric code.
3. **Everything downstream of "produce a `StandardizedRecord`" is paradigm-blind.** Metrics,
   statistical tests, and the prediction-agreement gate operate only on `StandardizedRecord`
   objects — they never know or care whether a record came from ML, DL, or LLM.
4. **Adding a 4th paradigm later means writing one new `BaseVulnDetector` subclass and one notebook
   — nothing in `pipeline_core.py` changes.**
5. **Ground-truth-dependent metrics are enabled by detection, not assumption** — checked once,
   against a completeness threshold (not just field presence), and the result gates which
   faithfulness metrics the metric library will even attempt to compute.

---

## 1. Core data model

```python
@dataclass
class Instance:
    instance_id: str                       # func_hash
    project: str                           # which project this instance belongs to
    code: str                              # full function source
    lines: List[str]                       # pre-split source lines
    label: int                             # ground-truth 0/1
    ground_truth_vuln_line: Optional[int]  # populated only if GroundTruthAvailability.available

@dataclass
class PredictionResult:
    y_pred: int
    y_score: float                  # probability or normalized score, [0,1]
    y_logit: Optional[float]        # raw/unbounded score if the model exposes one
                                     # (preferred for occlusion deltas - probability deltas
                                     # saturate, per the Phase 2.5 calibration finding)

class MaskingStrategy(Enum):
    SPECIAL_TOKEN = "special_token"   # e.g. [MASK] - in-distribution IF the model was
                                       # pretrained with MLM, out-of-distribution otherwise
    NEUTRAL_LINE = "neutral_line"     # in-distribution filler substitution
    # Extensible. The DL calibration step (4B.3) empirically picks the winner for that
    # paradigm rather than this enum hard-coding a default.

@dataclass
class ImportanceVector:
    values: List[float]        # one value per source line
    delta_kind: str             # "logit_delta" | "prob_delta" - recorded, not assumed
    masking_strategy: MaskingStrategy

@dataclass
class NativeExplanation:
    """Secondary, paradigm-native explanation. Never used as the primary stability signal."""
    kind: str                   # "shap" | "integrated_gradients" | "llm_rationale"
    payload: Any                 # numeric vector (SHAP/IG) or text (LLM rationale)

@dataclass
class StandardizedRecord:
    paradigm: str                # "ML" | "DL" | "LLM"
    source_project: str          # the project this model/context was built from
    seed: int                    # see SeedSemantics for what this means per paradigm
    target_project: str          # the project the evaluated instance belongs to
    is_within_project: bool      # target_project == source_project
    instance_id: str
    y_true: int
    prediction: PredictionResult
    importance: ImportanceVector
    native_explanation: Optional[NativeExplanation]
    config_hash: str             # hash of the run config, for reproducibility
    timestamp: str

@dataclass
class SeedSemantics:
    """Documents what 'seed' structurally means for a paradigm - required because ML/DL/LLM
    seeds are NOT the same kind of thing, and the paper needs to say so explicitly rather than
    imply equivalence."""
    paradigm: str
    description: str
    # ML:  "sklearn random_state controlling bootstrap sampling and feature subsampling"
    # DL:  "weight initialization + optimizer/data-shuffling seed"
    # LLM: "index into 5 independent bootstrap resamples of the exemplar candidate pool"
```

---

## 2. The `Model` interface

```python
class BaseVulnDetector(ABC):
    def __init__(self, seed: int, config: "ModelConfig"): ...

    @abstractmethod
    def prepare(self, train_instances: List[Instance]) -> None:
        """ML/DL: fit/fine-tune on this seed's view of the training data.
        LLM: store the retrieval context (bootstrap exemplar pool) for this seed. No training."""

    @abstractmethod
    def predict(self, instance: Instance) -> PredictionResult: ...

    def predict_batch(self, instances: List[Instance]) -> List[PredictionResult]:
        """Default: loops predict(). Override for batching efficiency (DL/LLM will likely want to)."""
        return [self.predict(i) for i in instances]

    @abstractmethod
    def mask_line(self, instance: Instance, line_idx: int, strategy: MaskingStrategy) -> Instance:
        """Return a COPY of instance with line_idx masked. This is the one piece of real
        paradigm-specific mechanics: ML zeroes a feature slice, DL substitutes tokens, LLM
        edits the prompt's source-code block."""

    def native_explain(self, instance: Instance) -> Optional[NativeExplanation]:
        """Default: None. Override to provide SHAP (ML) / Integrated Gradients (DL) /
        rationale (LLM)."""
        return None

    @abstractmethod
    def seed_semantics(self) -> SeedSemantics: ...

    @abstractmethod
    def supported_masking_strategies(self) -> List[MaskingStrategy]: ...
```

### Paradigm subclasses (contracts declared now, bodies in 4B.2/4B.3/4B.4)

```python
class MLDetector(BaseVulnDetector):
    """RandomForest on TF-IDF features. mask_line() zeroes the corresponding feature slice."""

class DLDetector(BaseVulnDetector):
    """Fine-tuned CodeBERT. mask_line() substitutes tokens per whichever MaskingStrategy
    wins the empirical face-validity check in 4B.3 - not assumed from the toy pilot."""

class LLMDetector(BaseVulnDetector):
    """Frozen LLM + retrieval over a bootstrap exemplar pool. Never talks to a model directly -
    delegates to an injected LLMBackend (below). mask_line() edits the target snippet inside
    the constructed prompt."""
    def __init__(self, seed: int, config: "ModelConfig", backend: "LLMBackend"): ...
```

### LLM backend abstraction (the model-agnostic piece, designed now / implemented later)

```python
class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> "LLMResponse": ...

    @abstractmethod
    def supports_logprobs(self) -> bool: ...
    """Determines whether PredictionResult.y_logit can be populated, or whether the detector
    falls back to a parsed verbalized-confidence score."""

@dataclass
class LLMResponse:
    text: str
    parsed_label: int
    parsed_score: float
    raw: Any   # original response object, kept for debugging/audit

# Concrete backends - NOT implemented in 4B.1, written only once the cost/runtime decision
# point (after the partial 4B.5 run) is reached:
#   class OpenAIBackend(LLMBackend): ...
#   class LocalHFBackend(LLMBackend): ...
```

---

## 3. Shared occlusion engine

```python
class OcclusionExplainer:
    def __init__(self, delta_fn: Callable[[float, float], float]):
        """delta_fn computes importance from (base_score, masked_score). Logit-delta preferred;
        probability-delta available as fallback for models that don't expose logits - but the
        choice is recorded in ImportanceVector.delta_kind, never silent."""

    def explain(self, model: BaseVulnDetector, instance: Instance,
                strategy: MaskingStrategy) -> ImportanceVector:
        """The ONE place occlusion is implemented. Calls model.predict() and model.mask_line()
        only - depends on nothing paradigm-specific. Written once in 4B.1, used unchanged by
        ML, DL, and LLM."""
```

---

## 4. Ground-truth detection (auto, with completeness threshold)

```python
@dataclass
class GroundTruthAvailability:
    available: bool
    field_name: Optional[str]
    completeness_fraction: float        # fraction non-null, not just "does the column exist"
    enabled_metrics: List[str]           # [] if unavailable, else e.g. ["top_n_accuracy","ifa","r_at_20_loc"]

class GroundTruthDetector:
    def __init__(self, completeness_threshold: float = 0.8):
        """Threshold, not just presence - a 95%-null field should not silently enable
        ground-truth metrics that then run on almost no data. Mirrors the project_url
        completeness lesson from Phase 4A."""

    def detect(self, df: pd.DataFrame) -> GroundTruthAvailability: ...
```

Runs once, at the start of 4B.1's execution, before any paradigm notebook runs. Result is
serialized to `ground_truth_report.json` and read by every downstream notebook — never
re-detected or assumed differently in different places.

---

## 5. Metric library

```python
@dataclass
class PerformanceMetrics:
    mcc: float; pr_auc: float; f1: float; precision: float; recall: float
    accuracy: float; roc_auc: float

def compute_performance_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                  y_score: np.ndarray) -> PerformanceMetrics: ...

@dataclass
class StabilityMetrics:
    top_k_jaccard: float
    top_k_jaccard_chance: float          # permutation-based null, per metric chosen in Phase 2.5
    spearman: float                       # secondary/diagnostic only
    spearman_chance: float
    kendall: float
    kendall_chance: float

def compute_stability(importance_vectors: List[ImportanceVector], k: int) -> StabilityMetrics: ...

def permutation_chance_baseline(metric_fn: Callable, vector_length: int,
                                  n_permutations: int = 1000) -> float:
    """Shared utility - every stability number gets reported against this, not as a raw value."""

@dataclass
class FaithfulnessMetrics:
    infidelity: float                      # always computed, no ground truth needed
    top_n_accuracy: Optional[float]        # only if GroundTruthAvailability.available
    ifa: Optional[float]
    r_at_20_loc: Optional[float]

def compute_faithfulness(model: BaseVulnDetector, instance: Instance,
                          importance: ImportanceVector,
                          gt: GroundTruthAvailability) -> FaithfulnessMetrics: ...
```

---

## 6. Statistical testing

```python
@dataclass
class FriedmanResult:
    statistic: float; p_value: float; n_paradigms: int; n_observations: int

def friedman_test(metric_matrix: pd.DataFrame) -> FriedmanResult:
    """metric_matrix: rows = project-pairs or instances, columns = paradigms."""

@dataclass
class PairwiseResult:
    pair: Tuple[str, str]; statistic: float; p_value: float
    p_value_corrected: float; effect_size_a12: float

def wilcoxon_posthoc(metric_matrix: pd.DataFrame) -> List[PairwiseResult]: ...

def vargha_delaney_a12(a: np.ndarray, b: np.ndarray) -> float: ...

def holm_bonferroni_correction(p_values: List[float]) -> List[float]:
    """Applied across the PRE-REGISTERED primary comparisons (H1, H2, H3) - exploratory
    comparisons reported separately, uncorrected, and labeled as exploratory."""
```

---

## 7. Prediction-agreement gate (mandatory, runs before explanation comparison)

```python
@dataclass
class AgreementReport:
    passed: bool
    agreement_fraction: float
    threshold: float
    details: pd.DataFrame

def check_prediction_agreement(records: List[StandardizedRecord],
                                 threshold: float = 0.8) -> AgreementReport:
    """Groups records by (target_project, instance_id), compares y_pred across the
    paradigms/seeds being compared. This is the gate from the Phase 2.5 calibration pilot's
    biggest lesson - explanation disagreement is uninterpretable if predictions already
    disagree. Called explicitly in 4B.6, before H1-H3 are touched."""
```

---

## 8. Artifact naming & storage

| Artifact | Producer | Format | Notes |
|---|---|---|---|
| `phase4a2_artifacts.pkl` | Phase 4A.2 | pickle | existing input |
| `ground_truth_report.json` | 4B.1 | JSON | read by every downstream notebook |
| `pipeline_core.py` | 4B.1 | Python module | imported, not re-derived, by every notebook |
| `ml_records.parquet` | 4B.2 | **Parquet, not pickle** | see note below |
| `dl_records.parquet` | 4B.3 | Parquet | |
| `llm_records.parquet` | 4B.4 | Parquet | |
| `calibration_report_{paradigm}.json` | 4B.2/4B.3/4B.4 | JSON | face-validity + noise-floor results, per paradigm |
| `axis1_table.csv`, `axis2_table.csv` | 4B.5 | CSV | |
| `agreement_report.json` | 4B.6 | JSON | gate result, checked before anything else in 4B.6 |
| `results_summary.json` + figures | 4B.6 | JSON + images | final paper-ready outputs |

**Why Parquet instead of pickle for records specifically:** we already hit a version-fragility
failure this session (the Hugging Face `SplitInfo` error) caused by stale serialized metadata
not matching a newer library version, and separately flagged pickle's fragility when discussing
what should/shouldn't go into the GitHub repo. `StandardizedRecord` is flat and mostly
numeric/list/string — trivially representable as a DataFrame and saved as Parquet, which is
columnar, language-agnostic, and doesn't break across Python/library versions the way a pickled
custom class can. Reserve pickle only for `phase4a2_artifacts.pkl`-style objects with nested
structure that's awkward to flatten (and even that's a calculated risk, already taken).

---

## 9. Execution orchestration

```python
class EvaluationRunner:
    def __init__(self, artifacts: "Phase4AArtifacts", ground_truth: GroundTruthAvailability,
                 config: "RunConfig"): ...

    def run_paradigm(self, detector_cls: Type[BaseVulnDetector],
                      paradigm_name: str) -> List[StandardizedRecord]:
        """
        For each source project p in LOCKED_PROJECTS (+ ablation projects where applicable):
          For each seed s in range(N_SEEDS):
            model = detector_cls(seed=s, config=...)
            model.prepare(project_splits[p]['train'])
            run_calibration_check(model, p)          # logs to calibration_report_{paradigm}.json
            For each target project t in LOCKED_PROJECTS:
              eval_instances = (project_splits[t]['holdout'] if t == p
                                else explanation_subsamples[t])
              for instance in eval_instances:
                  pred = model.predict(instance)
                  importance = occlusion_explainer.explain(model, instance, chosen_strategy)
                  native = model.native_explain(instance)
                  records.append(StandardizedRecord(...))
        return records
        """
```

This single method, called identically from 4B.2 (`run_paradigm(MLDetector, "ML")`), 4B.3
(`run_paradigm(DLDetector, "DL")`), and eventually 4B.4 (`run_paradigm(LLMDetector, "LLM")`), is
what "avoids duplicated computation" in practice — the loop structure, evaluation-instance
selection logic, and record construction exist in exactly one place.

---

## 10. Extensibility statement

A future 4th paradigm requires: (1) a new `BaseVulnDetector` subclass implementing `prepare()`,
`predict()`, `mask_line()`, `seed_semantics()`, `supported_masking_strategies()`; (2) one thin
notebook calling `EvaluationRunner.run_paradigm()`. Nothing in `pipeline_core.py`'s metrics,
statistical tests, gate, or orchestration logic changes.

## 11. Open items carried into implementation (not blocking architecture approval)

- Exact `delta_fn` (logit vs. probability) is chosen empirically per paradigm during that
  paradigm's calibration step, not fixed here.
- Exact `k` for top-k Jaccard may need tuning once real importance vectors exist (the toy pilot
  used function length 6; real functions will be longer).
- `MaskingStrategy` winner for DL is determined empirically in 4B.3, not assumed.
- `LLMBackend` concrete implementations are deferred per the agreed sequencing.
