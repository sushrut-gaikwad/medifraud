"""Phase 6: put the three layers side by side for each provider.

Run:  python -m src.fusion --dataset original|injected [--sample]   (after src.models)
Writes risk_*.parquet (one row per provider) and reason_codes_*.json

risk = 100 * calibrated XGBoost probability. Nothing is blended in, no minimum scores.
Calibration is one increasing curve (Platt: 2 numbers) fitted on the ORIGINAL data's
out-of-fold scores and used for every provider in both datasets, so the order never changes.
The other layers are separate lanes and badges, not points:
  rule violation  at least one high-severity rule hit
  ring            member of a suspected ring
  unusual         anomaly score in the top 5% ("Unusual billing")
Labels are used to fit the curve and in the printed report.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

from config import settings as cfg
from src.rules import RULES

HIGH, MEDIUM = 70, 40
UNUSUAL_TOP = 0.05
STATUS = {"High": "Review", "Medium": "Monitor", "Low": "No action"}


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_curve(p, y) -> LogisticRegression:
    """Platt scaling, with almost no regularisation."""
    curve = LogisticRegression(C=1e6).fit(logit(p), y)
    if curve.coef_[0, 0] <= 0:
        sys.exit("ERROR: calibration curve is not increasing, so it would change the ranking.")
    return curve


def combine(scores, rules, graph, curve) -> pd.DataFrame:
    df = scores.merge(rules, on="Provider").merge(graph, on="Provider")
    if not len(df) == len(scores) == len(rules) == len(graph):
        sys.exit("ERROR: scores, rules and graph disagree. Rerun the earlier stages.")
    # Not rounded: rounding would create ties and change the ranking.
    df["risk"] = 100.0 * curve.predict_proba(logit(df["xgb_prob"]))[:, 1]
    df["tier"] = np.select([df["risk"] >= HIGH, df["risk"] >= MEDIUM], ["High", "Medium"], "Low")
    df["status"] = df["tier"].map(STATUS)
    df["rule_violation"] = df["high_hits"] > 0
    df["anomaly_pct"] = df["anomaly_score"].rank(pct=True)
    df["unusual"] = df["anomaly_pct"] > 1 - UNUSUAL_TOP
    return df


def reason_codes(row, shap_reasons, rings) -> dict:
    """Reasons grouped by layer, strongest first inside each layer."""
    order = {"high": 0, "medium": 1, "low": 2}
    rules = [{"code": r.id, "scheme": r.scheme, "severity": r.severity,
              "text": f"{r.name}: {int(row[f'{r.id}_hits'])} claim"
                      f"{'s' if row[f'{r.id}_hits'] != 1 else ''}"}
             for r in sorted(RULES, key=lambda r: order[r.severity]) if row[f"{r.id}_hits"] > 0]
    graph = []
    if row["suspected_ring"]:
        c = rings.loc[row["ring"]]
        graph.append({"code": "RING", "scheme": "S5", "text":
                      f"In a suspected ring of {int(c['size'])} providers whose links share "
                      f"{c['mean_shared']:.0f} patients on average, far more than expected from "
                      "where their patients live"})
    ml = [{"code": "SHAP", "scheme": "S4", "text": r["text"]} for r in shap_reasons]
    if row["unusual"]:
        ml.append({"code": "UNUSUAL", "scheme": "S4", "text":
                   f"Unusual billing: in the most unusual {UNUSUAL_TOP:.0%} of providers "
                   "(not part of the score)"})
    return {"rules": rules, "ml": ml, "graph": graph}


def schemes_of(row) -> list:
    """S1-S3 from rules, S4 from the model or R005, S5 from a suspected ring."""
    found = {r.scheme for r in RULES if r.scheme != "DATA" and row[f"{r.id}_hits"] > 0}
    if row["xgb_prob"] >= 0.5:
        found.add("S4")
    if row["suspected_ring"]:
        found.add("S5")
    return sorted(found)


def top_reason(codes) -> str:
    """The risk ranking is the model's ranking, so the model's reason comes first."""
    for group in (codes["ml"], codes["graph"], codes["rules"]):
        if group:
            return group[0]["text"]
    return "No unusual activity found"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["original", "injected"], default="original")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    out = lambda n: cfg.output_path(n, args.dataset, args.sample)
    need = ["scores.parquet", "rule_providers.parquet", "graph_features.parquet",
            "rings.parquet", "reasons.json"]
    missing = [out(n).name for n in need if not out(n).exists()]
    if missing:
        sys.exit(f"ERROR: missing {missing}. Run the earlier stages first.")
    cal_path = cfg.output_path("scores.parquet", "original", args.sample)
    if not cal_path.exists():
        sys.exit(f"ERROR: {cal_path.name} not found. Run src.models on the original data first.")
    cal = pd.read_parquet(cal_path)
    curve = fit_curve(cal["xgb_prob"], cal["label"])
    df = combine(pd.read_parquet(out("scores.parquet")),
                 pd.read_parquet(out("rule_providers.parquet")),
                 pd.read_parquet(out("graph_features.parquet")), curve)
    rings = pd.read_parquet(out("rings.parquet")).set_index("ring")
    shap_all = json.loads(out("reasons.json").read_text(encoding="utf-8"))

    codes = {}
    for _, row in df.iterrows():
        c = reason_codes(row, shap_all[row["Provider"]]["reasons"], rings)
        codes[row["Provider"]] = {**c, "schemes": schemes_of(row), "top_reason": top_reason(c)}
    df = df.sort_values(["risk", "Provider"], ascending=[False, True], ignore_index=True)
    df.to_parquet(out("risk.parquet"), index=False)
    out("reason_codes.json").write_text(json.dumps(codes, ensure_ascii=False), encoding="utf-8")

    print(f"== Risk: {args.dataset}{' (sample)' if args.sample else ''} ==")
    t = df.groupby("tier")["label"].agg(providers="size", labelled_fraud="sum").reindex(
        ["High", "Medium", "Low"]).fillna(0).astype(int)
    print(t.to_string())
    risk_ap = average_precision_score(df["label"], df["risk"])
    xgb_ap = average_precision_score(df["label"], df["xgb_prob"])
    print(f"  out-of-fold PR-AUC: risk {risk_ap:.6f}, XGBoost alone {xgb_ap:.6f}, "
          f"{'match' if abs(risk_ap - xgb_ap) < 1e-9 else 'MISMATCH'}")
    y = df["label"].to_numpy()
    print(f"  curve: logit(risk) = {curve.coef_[0, 0]:.3f} * logit(p) {curve.intercept_[0]:+.3f}; "
          f"max risk {df['risk'].max():.2f}, mean {df['risk'].mean():.2f} (fraud rate {100 * y.mean():.2f})")
    # Fair check: each provider's curve is fitted without that provider.
    held = np.zeros(len(df))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=cfg.SEED).split(held, y):
        held[te] = fit_curve(df["xgb_prob"].iloc[tr], y[tr]).predict_proba(logit(df["xgb_prob"].iloc[te]))[:, 1]
    print(f"  Brier error: raw {brier_score_loss(y, df['xgb_prob']):.4f}, this curve "
          f"{brier_score_loss(y, df['risk'] / 100):.4f}, curve fitted without the provider {brier_score_loss(y, held):.4f}")
    bands = pd.cut(df["risk"], [-1, 1, 10, 40, 70, 90, 100])
    print(df.groupby(bands, observed=True)["label"].agg(["size", "sum", "mean"]).round(3).to_string())
    for cut in (30, 40, 50, 60):
        s = df["risk"] >= cut
        print(f"  risk >= {cut}: {s.sum()} providers, {df.loc[s, 'label'].sum()} labelled fraud ({df.loc[s, 'label'].mean():.0%})")
    print(f"  labelled fraud in top 100: {df['label'].head(100).sum()}")
    for name in ("rule_violation", "suspected_ring", "unusual"):
        print(f"  {name}: {df[name].sum()} providers, {df.loc[df[name], 'label'].sum()} labelled fraud, "
              f"{(df[name] & (df['tier'] == 'Low')).sum()} in Low")
    print(f"Done in {time.time() - start:.1f}s\n")


if __name__ == "__main__":
    main()
