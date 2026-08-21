"""Phase C: MCC/F1 on the 100 complete LLM pairs vs paper ML/DL on the same IDs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[3]
PRED_PATH = ROOT / "results" / "output" / "phaseb" / "phaseB_llm_predictions.csv"
SAMPLE_PATH = ROOT / "results" / "output" / "phaseA" / "phaseA_sample.csv"
ML_PATH = ROOT / "results" / "ML" / "ml_records.parquet"
DL_PATH = ROOT / "results" / "DL" / "dl_records.parquet"
OUT_DIR = ROOT / "results" / "output" / "phaseC"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def as_bool(v):
    if v is True or v is False:
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def metrics(y_true, y_pred, label: str) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = int(len(y_true))
    n_pos = int(y_true.sum())
    n_pred_pos = int(y_pred.sum())
    return {
        "label": label,
        "n": n,
        "n_vuln_gold": n_pos,
        "n_vuln_pred": n_pred_pos,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if n and len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def norm_hash(s) -> str:
    """Normalize scientific-notation hashes so sample and parquet strings match."""
    t = str(s).strip()
    try:
        return format(float(t), ".16e")
    except Exception:
        return t


def load_complete() -> pd.DataFrame:
    preds = pd.read_csv(PRED_PATH)
    preds = preds[preds["status"].astype(str).str.lower() == "complete"].copy()
    preds["base_pred"] = preds["base_vulnerable"].map(as_bool).astype(int)
    preds["rag_pred"] = preds["rag_vulnerable"].map(as_bool).astype(int)
    preds["y_true"] = preds["target"].astype(int)
    preds["row_key"] = preds["row_key"].astype(str)
    sample = pd.read_csv(SAMPLE_PATH, dtype={"func_hash_str": str})
    sample["row_key"] = sample["row_key"].astype(str)
    sample["func_hash_norm"] = sample["func_hash_str"].map(norm_hash)
    keep = sample[["row_key", "idx", "func_hash_str", "func_hash_norm", "cwe_str"]].drop_duplicates("row_key")
    out = preds.merge(keep, on="row_key", how="left")
    assert out["func_hash_str"].notna().all(), "row_key missing from Phase A sample"
    assert (out["y_true"] == out["target"].astype(int)).all()
    return out


def load_within(path: Path, paradigm: str) -> pd.DataFrame:
    rec = pd.read_parquet(path, columns=[
        "paradigm", "source_project", "seed", "target_project",
        "is_within_project", "instance_id", "y_true", "y_pred", "y_score",
    ])
    rec = rec[rec["is_within_project"] == True].copy()
    rec = rec[rec["target_project"].isin(["linux", "php-src"])].copy()
    rec["instance_norm"] = rec["instance_id"].map(norm_hash)
    rec["paradigm"] = paradigm
    return rec


def match_paper(complete: pd.DataFrame, rec: pd.DataFrame, paradigm: str) -> tuple[pd.DataFrame, dict]:
    """Attach paper preds. Primary join: normalized func_hash. Report coverage."""
    left = complete[["row_key", "project", "y_true", "func_hash_str", "func_hash_norm"]].copy()
    rec = rec.copy()
    rec["instance_id"] = rec["instance_id"].astype(str)
    joined = left.merge(
        rec,
        left_on=["func_hash_str", "project"],
        right_on=["instance_id", "target_project"],
        how="left",
        suffixes=("", "_rec"),
    )
    if joined["y_pred"].notna().sum() < len(left):
        leftover = left[~left["row_key"].isin(joined.loc[joined["y_pred"].notna(), "row_key"])]
        extra = leftover.merge(
            rec,
            left_on=["func_hash_norm", "project"],
            right_on=["instance_norm", "target_project"],
            how="left",
            suffixes=("", "_rec"),
        )
        joined = pd.concat([joined[joined["y_pred"].notna()], extra], ignore_index=True)
    hit = joined[joined["y_pred"].notna()].copy()
    n_ids = left["row_key"].nunique()
    n_matched = hit["row_key"].nunique()
    seeds = sorted(hit["seed"].dropna().unique().tolist()) if n_matched else []
    info = {
        "paradigm": paradigm,
        "n_llm_ids": n_ids,
        "n_matched_ids": int(n_matched),
        "n_unmatched_ids": int(n_ids - n_matched),
        "n_seed_rows": int(len(hit)),
        "seeds": [int(s) for s in seeds],
        "unmatched_keys": sorted(set(left["row_key"]) - set(hit["row_key"])),
    }
    return hit, info


def majority_vote(hit: pd.DataFrame) -> pd.DataFrame:
    g = (
        hit.groupby("row_key", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            project=("project", "first"),
            y_pred=("y_pred", lambda s: int(s.astype(int).mode().iloc[0])),
            y_score=("y_score", "mean"),
            n_seeds=("seed", "nunique"),
        )
    )
    return g


def per_seed_metrics(hit: pd.DataFrame, prefix: str) -> list[dict]:
    rows = []
    for seed, g in hit.groupby("seed"):
        # one row per id
        one = g.drop_duplicates("row_key")
        m = metrics(one["y_true"], one["y_pred"].astype(int), f"{prefix}_seed{int(seed)}")
        m["seed"] = int(seed)
        rows.append(m)
    return rows


def mean_seed_row(seed_rows: list[dict], label: str) -> dict:
    keys = ["mcc", "f1", "precision", "recall", "accuracy"]
    out = {"label": label, "n": seed_rows[0]["n"], "n_vuln_gold": seed_rows[0]["n_vuln_gold"]}
    for k in keys:
        vals = [r[k] for r in seed_rows]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["n_seeds"] = len(seed_rows)
    return out


def slice_metrics(df: pd.DataFrame, y_pred_col: str, label: str) -> list[dict]:
    rows = [metrics(df["y_true"], df[y_pred_col], label)]
    for proj, g in df.groupby("project"):
        rows.append(metrics(g["y_true"], g[y_pred_col], f"{label} | {proj}"))
    return rows


def main() -> None:
    complete = load_complete()
    print("LLM complete", len(complete), complete.groupby(["project", "y_true"]).size().to_dict())

    llm_rows = []
    llm_rows += slice_metrics(complete, "base_pred", "LLM baseline (no CWE)")
    llm_rows += slice_metrics(complete, "rag_pred", "LLM + CWE retrieval")

    agree = int((complete["base_pred"] == complete["rag_pred"]).sum())
    both_right = int(((complete["base_pred"] == complete["y_true"]) & (complete["rag_pred"] == complete["y_true"])).sum())
    rag_fix = int(((complete["base_pred"] != complete["y_true"]) & (complete["rag_pred"] == complete["y_true"])).sum())
    rag_break = int(((complete["base_pred"] == complete["y_true"]) & (complete["rag_pred"] != complete["y_true"])).sum())

    ml = load_within(ML_PATH, "ML")
    dl = load_within(DL_PATH, "DL")
    ml_hit, ml_info = match_paper(complete, ml, "ML")
    dl_hit, dl_info = match_paper(complete, dl, "DL")
    print("ML match", ml_info)
    print("DL match", dl_info)

    paper_rows = []
    paper_seed_rows = []
    for hit, info, name in ((ml_hit, ml_info, "Paper ML (TF-IDF+RF)"), (dl_hit, dl_info, "Paper DL (CodeBERT)")):
        if info["n_matched_ids"] == 0:
            continue
        seeds = per_seed_metrics(hit, name)
        paper_seed_rows.extend(seeds)
        paper_rows.append(mean_seed_row(seeds, f"{name} mean-over-seeds"))
        maj = majority_vote(hit)
        paper_rows += slice_metrics(maj, "y_pred", f"{name} majority-vote")

    all_rows = llm_rows + paper_rows
    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(OUT_DIR / "phaseC_metrics.csv", index=False)
    pd.DataFrame(paper_seed_rows).to_csv(OUT_DIR / "phaseC_paper_per_seed.csv", index=False)

    complete_out = complete[[
        "row_key", "project", "y_true", "gold_cwe", "base_pred", "rag_pred",
        "base_cwe", "rag_cwe", "func_hash_str", "model",
    ]].copy()
    complete_out.to_csv(OUT_DIR / "phaseC_llm100.csv", index=False)

    summary = {
        "n_complete": int(len(complete)),
        "model": str(complete["model"].iloc[0]),
        "project_counts": complete.groupby("project").size().to_dict(),
        "gold_counts": complete.groupby(["project", "y_true"]).size().astype(int).to_dict(),
        "llm_agree": agree,
        "both_correct": both_right,
        "retrieval_fixes_baseline": rag_fix,
        "retrieval_breaks_baseline": rag_break,
        "net_retrieval": rag_fix - rag_break,
        "ml_join": ml_info,
        "dl_join": dl_info,
        "headline": {r["label"]: {k: r[k] for k in ("n", "mcc", "f1", "precision", "recall", "accuracy", "tp", "fp", "tn", "fn") if k in r} for r in all_rows if " | " not in r["label"]},
    }
    # json-safe gold_counts
    summary["gold_counts"] = {f"{k[0]}:{int(k[1])}": int(v) for k, v in complete.groupby(["project", "y_true"]).size().items()}
    (OUT_DIR / "phaseC_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== HEADLINE =====")
    print(metrics_df[metrics_df["label"].map(lambda s: " | " not in s)][
        ["label", "n", "mcc", "f1", "precision", "recall", "accuracy"]
    ].to_string(index=False))
    print("\nagree", agree, "fix", rag_fix, "break", rag_break, "net", rag_fix - rag_break)
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
