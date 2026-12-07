# MediFraud: health insurance fraud detection

## The problem

Insurers receive too many claims to check by hand. MediFraud shows investigators which
providers to look at first, and explains why. A person makes the final decision.

Data: Kaggle "Healthcare Provider Fraud Detection Analysis" (5,410 providers, 138,556 patients,
558,211 claims). 506 providers (9.4%) are labelled as fraud. Labels are per provider, not per claim.

## Three lanes

Each layer has its own lane, because each answers a different question. They are **not** blended
into one score.

| Lane | Question | Sorted by |
|---|---|---|
| **Risk ranking** | Whose billing looks like known fraud? | Risk score: calibrated XGBoost probability × 100 |
| **Rule violations** | Who broke a clear rule? | Number of high-severity hits |
| **Rings** | Who shares far more patients than expected? | Ring tightness, then overlap |

A provider can be in several lanes. Every row shows badges: *Rule violation*, *Ring* and
*Unusual billing* (the most unusual 5% by Isolation Forest). Badges add no points to the risk score.

> **Rule violations would normally be auto-denied at the claim level.** A real insurer would
> reject a duplicate claim, or one dated after a patient's death, before paying it. We list
> providers here because our data has provider labels and the demo is about investigation.

```
                    +--> Rules (6 checks) ------------> Rule violations lane
Claims --> DuckDB --+--> XGBoost + SHAP --------------> Risk ranking lane
                    |    Isolation Forest ------------> "Unusual billing" badge
                    +--> Provider graph --------------> Rings lane
                                                              |
                         Investigator: Confirm fraud / Clear <+
```

Rule and graph results are also model inputs, so they can affect the XGBoost probability. They
add no points on top of it.

## Five schemes

| ID | Scheme | Layer |
|---|---|---|
| S1 | Billing for deceased patients | Rules |
| S2 | Duplicate / overlapping claims | Rules |
| S3 | Impossible physician activity | Rules |
| S4 | Abnormal billing / upcoding | ML |
| S5 | Collusion rings | Graph |

## Honest results

Fraud prediction uses the **original** data. PR-AUC measures how well fraud is ranked near the
top (1.0 is perfect).

| Ranking method | PR-AUC, 1,082 test providers | PR-AUC, all 5,410 providers | Labelled fraud in top 100 |
|---|---:|---:|---:|
| Random guessing | 0.093 | 0.094 | about 9 |
| Total money paid, no model | **0.743** | **0.686** | 93 |
| Our risk score | 0.732 | 0.682 | **96** |

The top 100 comes from all providers. Each score comes from a model that did not train on that
provider.

| Level (original data) | Providers | Labelled fraud |
|---|---:|---:|
| High (70 or more) | 194 | 167 (86%) |
| Medium (40 to 70) | 229 | 117 (51%) |
| Low (under 40) | 4,987 | 222 (4%) |

**Calibration:** XGBoost alone was too sure of itself (many scores above 99.9). We adjust every
score with one increasing curve, fitted on the original data's held-out predictions. The order of
providers, and so PR-AUC, stays exactly the same.

| Risk score | Providers | Average score | Really labelled fraud |
|---|---:|---:|---:|
| 90 to 100 | 80 | 94% | 98% |
| 70 to 90 | 114 | 81% | 78% |
| 40 to 70 | 229 | 53% | 51% |
| 10 to 40 | 588 | 22% | 22% |
| 0 to 10 | 4,399 | 2% | 2% |

The Brier error (lower is better) falls from 0.056 to 0.049, also when each provider is left out
of fitting its own curve.

| Model inputs | Test PR-AUC | Average of 5 tests |
|---|---:|---:|
| Billing | 0.704 | 0.670 |
| + rules | 0.737 | 0.670 |
| + rules + graph | 0.732 | 0.681 |

- **Ranking by money paid does about as well as our model.**
- **We miss fraud.** 222 of 506 labelled fraud providers (44%) are in Low.
- **Rules and graph do not clearly improve fraud prediction.** The differences are small compared
  with the variation between tests (about 0.04).
- **Scores are estimates.** They match the labels in this data, which may not cover all real fraud.

Planted cases (the **injected** data):

| Scheme | Found |
|---|---:|
| S1 | 83 of 83 |
| S2 | 75 of 75 |
| S3 | 42 of 42 |
| S5 | 4 of 4 ring providers |

- We designed these cases to fit our methods, so real fraud will be harder to find.
- S4 has no planted cases. The model found 63 of 101 labelled fraud providers in the test group.
- **Harder rings:** on unseen planted rings, the ring finder found 51 of 60. Our first version
  found 5. The original data has no unusual patient sharing once location is considered, so real
  data would be harder.
- The ring members' risk scores get help, because the model trains on other ring members. The
  graph finds the ring without fraud labels.

## How to run

Use Python 3.11. Put the four Kaggle Train CSVs in `data/raw/`.

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.pipeline --all --sample
.\.venv\Scripts\python -m uvicorn app:app --reload
```

bash on Mac or Linux:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.pipeline --all --sample
.venv/bin/python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000. **The sample pipeline replaces the website's data with sample data.**

For the full data, use Google Colab: run `scripts/make_colab_bundle.py`, then
`colab/run_pipeline.ipynb`, then `scripts/import_colab_results.py`.

To rebuild only the risk lanes from saved results (no Colab):

```powershell
.\.venv\Scripts\python -m src.pipeline --stage fusion
.\.venv\Scripts\python -m src.pipeline --stage export
```

## Demo script (about 4 minutes)

1. **Overview:** three lanes and five schemes. Say that the site shows data with planted cases.
2. **Risk queue, Risk ranking:** open the top provider and read its reasons and charts.
3. **Rule violations tab:** open one provider and show the exact claims.
4. **Rings tab, then Fraud network:** press *Highlight ring* and click a ring provider.
5. **Decide:** press *Confirm fraud*, then show the Decisions page.
6. **Honest results:** say that money alone ranks about as well, and what the lanes add: reasons,
   clear violations and rings.
