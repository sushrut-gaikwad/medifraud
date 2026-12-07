"""Phase 4, Layer 2: XGBoost + Isolation Forest + SHAP, split BY PROVIDER.

Run:  python -m src.models --dataset original|injected [--sample]   (after src.features, src.graph)
Writes (suffix = dataset and _sample):
  scores_*.parquet   xgb_prob and anomaly score per provider, always from a model
                     that did not train on that provider (5-fold)
  reasons_*.json     top 3 SHAP reasons per provider
  metrics_*.json     80/20 test metrics per feature set (ablation), 5-fold PR-AUC
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from config import settings as cfg
from src.features import BILLING_FEATURES, RULE_FEATURES
from src.graph import GRAPH_FEATURES, NEIGHBOUR_FEATURE, fraud_neighbour_ratio

FEATURE_SETS = {
    "a_billing": BILLING_FEATURES,
    "b_billing_rules": BILLING_FEATURES + RULE_FEATURES,
    "c_billing_rules_graph": BILLING_FEATURES + RULE_FEATURES + GRAPH_FEATURES + [NEIGHBOUR_FEATURE],
}

LABELS = {
    "n_claims": "Number of claims", "n_ip_claims": "Inpatient claims",
    "n_op_claims": "Outpatient claims", "n_benes": "Number of patients",
    "claims_per_bene": "Claims per patient", "total_reimb": "Total reimbursement",
    "ip_mean_reimb": "Avg inpatient reimbursement",
    "ip_median_reimb": "Median inpatient reimbursement",
    "ip_max_reimb": "Largest inpatient claim", "ip_total_reimb": "Total inpatient reimbursement",
    "op_mean_reimb": "Avg outpatient reimbursement",
    "op_median_reimb": "Median outpatient reimbursement",
    "op_max_reimb": "Largest outpatient claim",
    "op_total_reimb": "Total outpatient reimbursement",
    "ip_mean_los": "Avg inpatient stay (days)", "mean_diag_codes": "Diagnosis codes per claim",
    "mean_proc_codes": "Procedure codes per claim", "n_attending": "Number of attending physicians",
    "pct_chronic4": "Share of patients with 4+ chronic conditions",
    "mean_age": "Average patient age", "total_hits": "Rule hits", "total_rate": "Rule hits per claim",
    "multi_provider_md_share": "Share of claims by physicians seen at 2+ providers that day",
    "max_providers_per_md_day": "Most providers billed by one of its physicians in a day",
    "degree": "Connected providers", "weighted_degree": "Shared patients across connections",
    "pagerank": "Network centrality (x1000)", "community_size": "Size of its provider group",
    "ring_score": "Score of its suspected ring",
    "shared_patient_ratio": "Share of patients also seen by other providers",
    "fraud_neighbour_ratio": "Share of its connections that go to known-fraud providers",
}
for _r in range(1, 7):
    LABELS[f"R00{_r}_hits"], LABELS[f"R00{_r}_rate"] = f"R00{_r} hits", f"R00{_r} hits per claim"


def reason_text(feature: str, value, median) -> str:
    """One readable sentence for a feature that raises the risk."""
    if pd.isna(value):
        base = feature.removeprefix("peer_")
        return f"{LABELS[base]}: none on record"
    if feature.startswith("peer_"):
        return f"{LABELS[feature.removeprefix('peer_')]} is {value:.1f}× state peers"
    if feature == "pagerank":
        fmt = lambda v: f"{1000 * v:.2f}"
    elif feature.endswith("_ratio") or feature.endswith("_share") or feature.endswith("_rate") or feature.startswith("pct_"):
        fmt = lambda v: f"{100 * v:.1f}%"
    elif "reimb" in feature:
        fmt = lambda v: f"${v:,.0f}"
    else:
        fmt = lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:,.1f}"
    return f"{LABELS[feature]}: {fmt(value)} (typical provider: {fmt(median)})"


def is_unusual(feature: str, value, median) -> bool:
    """Skip reasons like '1.0x state peers': a value within 20% of normal explains nothing."""
    if pd.isna(value):
        return True
    normal = 1.0 if feature.startswith("peer_") else median
    return abs(value - normal) > 0.2 * abs(normal)


def fit_xgb(X, y):
    return XGBClassifier(scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                         random_state=cfg.SEED, n_jobs=2).fit(X, y)


def fit_iso(X):
    """Isolation Forest; a missing value here means 'no inpatient activity', so 0."""
    return IsolationForest(random_state=cfg.SEED).fit(X.fillna(0))


def design(df, cols, y, tr, te, edges):
    """Train and test matrices. The label-based neighbour feature is built per split:
    test rows see training labels only; training rows see labels of OTHER inner folds,
    so a provider's own label never reaches its features, even through a neighbour."""
    X = df[[c for c in cols if c != NEIGHBOUR_FEATURE]].copy()
    if NEIGHBOUR_FEATURE not in cols:
        return X.iloc[tr], X.iloc[te]
    providers, values = df["Provider"], np.full(len(df), np.nan)

    def ratio(known_idx):
        known = np.zeros(len(df), dtype=bool)
        known[known_idx] = True
        return fraud_neighbour_ratio(edges, providers, y, known)

    values[te] = ratio(tr)[te]
    inner = StratifiedKFold(5, shuffle=True, random_state=cfg.SEED)
    for a, b in inner.split(tr, y[tr]):
        values[tr[b]] = ratio(tr[a])[tr[b]]
    X[NEIGHBOUR_FEATURE] = values
    return X.iloc[tr], X.iloc[te]


def metrics(y, p, label) -> dict:
    """Ranking metrics. precision@k is skipped when the test set is under 3k rows."""
    order = np.argsort(-p, kind="stable")
    out = {"model": label, "pr_auc": average_precision_score(y, p),
           "roc_auc": roc_auc_score(y, p), "recall": recall_score(y, p >= 0.5)}
    for k in (50, 100):
        out[f"precision@{k}"] = float(y[order[:k]].mean()) if len(y) >= 3 * k else None
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
            for k, v in out.items()}


def evaluate(df, y, train, test, folds, edges) -> list:
    """Ablation: the same split and folds for every feature set."""
    rows = []
    for name, cols in FEATURE_SETS.items():
        def prob(tr, te):
            Xtr, Xte = design(df, cols, y, tr, te, edges)
            return fit_xgb(Xtr, y[tr]).predict_proba(Xte)[:, 1]

        m = metrics(y[test], prob(train, test), f"xgb {name}")
        cv = [average_precision_score(y[te], prob(tr, te)) for tr, te in folds]
        m["cv_pr_auc_mean"], m["cv_pr_auc_std"] = (round(float(np.mean(cv)), 4),
                                                   round(float(np.std(cv)), 4))
        rows.append(m)
    X = df[BILLING_FEATURES]
    p = -fit_iso(X.iloc[train]).score_samples(X.iloc[test].fillna(0))
    m = metrics(y[test], p, "isolation forest (no labels)")
    m["recall"] = None  # no natural 0.5 threshold for an anomaly score
    return rows + [m]


def score_all(df, y, folds, cols, edges):
    """Out-of-fold scores and SHAP reasons, so no provider is judged by its own label."""
    prob, anom = np.zeros(len(df)), np.zeros(len(df))
    reasons = {}
    for tr, te in folds:
        Xtr, Xte = design(df, cols, y, tr, te, edges)
        model = fit_xgb(Xtr, y[tr])
        prob[te] = model.predict_proba(Xte)[:, 1]
        B = df[BILLING_FEATURES]
        anom[te] = -fit_iso(B.iloc[tr]).score_samples(B.iloc[te].fillna(0))
        values = shap.TreeExplainer(model).shap_values(Xte)
        med = Xtr.median()
        for i, (row, sv) in enumerate(zip(te, values)):
            # Strongest features that RAISE risk and are visibly unusual.
            top = [j for j in np.argsort(-sv) if sv[j] > 0
                   and is_unusual(cols[j], Xte.iat[i, j], med.iloc[j])][:3]
            def entry(j):
                v = Xte.iat[i, j]
                base = cols[j].removeprefix("peer_")
                return {"feature": cols[j], "shap": round(float(sv[j]), 4),
                        "label": LABELS[base] + (" vs state peers" if base != cols[j] else ""),
                        "value": None if pd.isna(v) else round(float(v), 4),
                        "text": reason_text(cols[j], v, med.iloc[j])}

            reasons[df["Provider"].iat[row]] = {
                "reasons": [entry(j) for j in top],
                "shap": [entry(j) for j in np.argsort(-np.abs(sv))[:8]]}  # for the chart
    scores = pd.DataFrame({"Provider": df["Provider"], "label": y,
                           "xgb_prob": prob, "anomaly_score": anom})
    return scores, reasons


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["original", "injected"], default="original")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    path = cfg.output_path("features.parquet", args.dataset, args.sample)
    if not path.exists():
        sys.exit(f"ERROR: {path.name} not found. Run src.features first.")
    graph = [cfg.output_path(f"graph_{n}.parquet", args.dataset, args.sample)
             for n in ("features", "edges")]
    if not all(g.exists() for g in graph):
        sys.exit("ERROR: graph files not found. Run src.graph first.")
    df = pd.read_parquet(path)
    n = len(df)
    df = df.merge(pd.read_parquet(graph[0], columns=["Provider"] + GRAPH_FEATURES), on="Provider")
    if len(df) != n:
        sys.exit("ERROR: features and graph disagree. Rerun rules, features and graph.")
    edges = pd.read_parquet(graph[1])
    y = df["label"].to_numpy()
    idx = np.arange(len(df))
    train, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=cfg.SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=cfg.SEED).split(idx, y))
    print(f"== Models: {args.dataset}{' (sample)' if args.sample else ''} == "
          f"{len(df):,} providers, {y.sum()} fraud; test set {len(test)} with {y[test].sum()} fraud")

    rows = evaluate(df, y, train, test, folds, edges)
    print(pd.DataFrame(rows).set_index("model").T.to_string())
    print(f"  (random guessing scores PR-AUC = {y[test].mean():.3f})")
    if args.sample:
        print("  SAMPLE RUN: numbers only prove the code works; do not quote them.")

    cols = list(FEATURE_SETS.values())[-1]
    scores, reasons = score_all(df, y, folds, cols, edges)
    out = lambda n: cfg.output_path(n, args.dataset, args.sample)
    scores.to_parquet(out("scores.parquet"), index=False)
    out("reasons.json").write_text(json.dumps(reasons, ensure_ascii=False), encoding="utf-8")
    out("metrics.json").write_text(json.dumps(
        {"dataset": args.dataset, "sample": args.sample, "n_test": len(test),
         "n_test_fraud": int(y[test].sum()), "base_rate": round(float(y[test].mean()), 4),
         "models": rows}, indent=2), encoding="utf-8")
    print("\nTop 3 providers by XGBoost (out-of-fold):")
    for r in scores.nlargest(3, "xgb_prob").itertuples():
        print(f"  {r.Provider} p={r.xgb_prob:.3f} label={r.label}")
        for x in reasons[r.Provider]["reasons"]:
            print("     -", x["text"])
    print(f"Done in {time.time() - start:.1f}s\n")


if __name__ == "__main__":
    main()
