# CLAUDE.md — Health Insurance Fraud Detection (Hackathon Build)

You are helping me build a hackathon project: a **3-layer health insurance fraud detection system**
(Rules + Machine Learning + Graph analytics) with a **web frontend** for the demo.
Speed matters, and so does a polished, reliable demo. Read this whole file before writing code.

---

## 0. Working rules (read first)

1. **Hackathon mode.** No Docker, no MLflow, no hyperparameter tuning, no big test suites.
   Write clear, working code with short docstrings. Do the simplest thing that fully works.
2. **Work in phases** (Section 7). At the end of each phase, STOP and give me:
   - what you built (3–5 bullets)
   - the exact commands to run it
   - anything I must do manually
   - a short "interview notes" paragraph explaining the key design decisions in simple words
   Then wait for me to say "next" (or for me to report Colab results).
3. **Run your own code** on the sample data and fix errors before reporting a phase as done.
4. **Never guess column names.** In Phase 1, read the real CSV headers and update Section 3
   of this file if anything differs.
5. Keep the code cross-platform (I may be on Windows): use `pathlib` and give commands that
   work in PowerShell and in bash.
6. Don't add features that aren't in this file without asking me first.

---

## 1. My machine — IMPORTANT constraints

- Intel i3 11th gen, **8 GB RAM**. The browser and editor already use part of that.
- Use **DuckDB** for joins and aggregations over claims. Don't load full claim tables into pandas
  with all columns. When you need pandas, select only the columns you need and use `category`
  dtypes for ID columns.
- Never build patient–patient or physician–patient *projected* graphs (they explode in size).
  Only build the **provider–provider** projection.
- No Neo4j. Use NetworkX + `networkx.community.louvain_communities`.
- Every pipeline script must support `--sample` (about 10% of providers, with all their claims) so
  you can test locally and quickly.

---

## 2. Google Colab hand-off protocol — FOLLOW EXACTLY

Some steps are too heavy for my laptop. A step is **HEAVY** if any of these is true:
- estimated peak RAM above ~3 GB, or
- estimated runtime above ~10 minutes on my machine, or
- it is the **full-data** run of: feature building + model training + SHAP + graph build
  (by default, assume the full-data pipeline run is HEAVY).

Develop and test everything locally with `--sample`. For the **full-data** run, do this:

### What you (Claude Code) do
1. Create `scripts/make_colab_bundle.py`, which zips `src/`, `config/`, and `requirements.txt`
   into `colab/colab_bundle.zip` (raw data is NOT included). Run it.
2. Create a self-contained notebook `colab/run_pipeline.ipynb` that:
   - Cell 1: installs dependencies (`pip install -q duckdb xgboost shap networkx scikit-learn pyarrow`)
   - Cell 2: mounts Google Drive (`from google.colab import drive; drive.mount('/content/drive')`)
   - Cell 3: sets `DRIVE_DIR = '/content/drive/MyDrive/fraud_hackathon'`, unzips
     `colab_bundle.zip` into `/content/project`, and copies the raw CSVs into `/content/project/data/raw/`
   - Cell 4: runs the full pipeline, for example `!cd /content/project && python -m src.pipeline --all`,
     and prints progress and timings
   - Cell 5: zips `data/outputs/` and `frontend/data/` into `results.zip`, copies it to `DRIVE_DIR`,
     and also triggers `files.download('results.zip')`
   - Every cell prints a clear "✅ done" or a readable error message.
3. Write `scripts/import_colab_results.py`, which unzips `results.zip` into the right local folders
   and checks that every expected output file exists (print a ✅/❌ checklist).
4. **STOP and print the instructions below for me in a clearly marked box**, filling in the real
   file names, expected runtime, and expected output files:

```
==================== ACTION NEEDED: RUN ON GOOGLE COLAB ====================
Why: <one line on why this step is heavy>

1. Open Google Drive and create a folder:  MyDrive/fraud_hackathon/
2. Upload into that folder:
     - colab/colab_bundle.zip           (from this project)
     - the raw CSVs from data/raw/      (<list exact file names>)
3. Go to https://colab.research.google.com -> File -> Upload notebook ->
   choose colab/run_pipeline.ipynb from this project.
4. (Optional, faster) Runtime -> Change runtime type -> keep CPU (a GPU is not needed).
5. Runtime -> Run all. When asked, allow Google Drive access.
6. Wait about <N> minutes. Every cell should end with "✅ done".
7. Download results.zip (it downloads automatically, or get it from MyDrive/fraud_hackathon/).
8. Put results.zip in this project's root folder, then run:
       python scripts/import_colab_results.py
9. Come back here and type:  colab done
If any cell fails: copy the full error text and paste it here.
=============================================================================
```

5. When I type "colab done", run the import checker, sanity-check the outputs (row counts, no
   empty files, label balance), then continue.

---

## 3. Dataset

Kaggle: **"Healthcare Provider Fraud Detection Analysis"**. I will put the CSVs in `data/raw/`.
Use only the **Train** files (they have labels). File names have numeric suffixes, so match by prefix:

- `Train-*.csv` → `Provider`, `PotentialFraud` (Yes/No). This is the **provider-level label**.
- `Train_Beneficiarydata-*.csv` → `BeneID, DOB, DOD, Gender, Race, RenalDiseaseIndicator, State,
  County, NoOfMonths_PartACov, NoOfMonths_PartBCov, ChronicCond_* (1=yes, 2=no),
  IPAnnualReimbursementAmt, IPAnnualDeductibleAmt, OPAnnualReimbursementAmt, OPAnnualDeductibleAmt`
- `Train_Inpatientdata-*.csv` → `BeneID, ClaimID, ClaimStartDt, ClaimEndDt, Provider,
  InscClaimAmtReimbursed, AttendingPhysician, OperatingPhysician, OtherPhysician, AdmissionDt,
  ClmAdmitDiagnosisCode, DeductibleAmtPaid, DischargeDt, DiagnosisGroupCode,
  ClmDiagnosisCode_1..10, ClmProcedureCode_1..6`
- `Train_Outpatientdata-*.csv` → same as inpatient, without AdmissionDt, DischargeDt, DiagnosisGroupCode

(Expected size: about 5.4k providers, 138k beneficiaries, 40k inpatient and 517k outpatient claims.
Verify this in Phase 1.)

Load everything into `data/fraud.duckdb` with a unified `claims` view
(column `claim_type` = 'IP' / 'OP').

---

## 4. Fraud schemes we detect (be explicit about these everywhere, including the UI)

| ID | Scheme | Layer | Detection |
|----|--------|-------|-----------|
| S1 | Billing for deceased patients | Rules | `ClaimStartDt > DOD` |
| S2 | Duplicate / overlapping claims | Rules | exact duplicates; same patient admitted (IP) at 2 providers with overlapping dates |
| S3 | Impossible physician activity | Rules | one physician on claims at too many distinct providers on the same day |
| S4 | Abnormal billing / upcoding | ML | provider billing far above peers (supervised + anomaly detection) |
| S5 | Collusion rings / patient sharing | Graph | provider communities with unusually high shared-patient overlap |

### Rules (a Python list of rule objects: id, scheme, name, severity, description, function)
- R001 (S1, high): claim start after date of death
- R002 (S2, high): exact duplicate: same BeneID + Provider + ClaimStartDt + ClmDiagnosisCode_1 + amount, different ClaimID
- R003 (S2, medium): overlapping inpatient stays for the same BeneID at different providers.
  Same-day transfers are excluded (one stay's discharge date == the other stay's admission date).
  Medium, not high: on the original data only 39% of flagged providers are labelled fraud.
- R004 (S3, medium): AttendingPhysician appears at ≥ 4 distinct providers on one day
  (fixed limit; the 99.9th percentile is only 2 and real physicians reach 3; print N).
  The softer signal is kept as two provider-level ML features: share of claims involving a
  physician who billed at 2+ distinct providers that day, and max distinct providers per
  physician-day among the provider's claims.
- R005 (S4, medium): claim amount above the 99.5th percentile for its DiagnosisGroupCode (IP) or overall (OP)
- R006 (data integrity, low): end date before start date, or discharge before admission

Output: `data/outputs/rule_hits.parquet` (ClaimID, Provider, rule_id, scheme, severity, detail)
and provider-level rule-hit counts and rates.

---

## 5. Synthetic fraud injection (demo hero cases + ground truth)

The real data may have few or no S1 cases, so build `src/inject.py`. It writes an **injected copy**
of the data (`data/fraud_injected.duckdb`) plus `data/outputs/injected_ground_truth.csv`
(columns: scheme, claim_or_provider_id, note). Fixed random seed. Inject:

- S1: set a DOD for ~40 beneficiaries, then add 1–3 claims after that date
- S2: ~60 exact duplicates and ~15 overlapping IP stays
- S3: 2 physicians billing at 6+ providers on the same days
- S5: **one obvious ring.** Create 4 new providers and 2 physicians sharing ~60 beneficiaries
  with heavy cross-billing. Label those providers as fraud. This is the demo's hero case
  (provider IDs `PRV_RING_1..4`).

**Evaluation rule (honesty):** ML metrics and the ablation table are computed on the ORIGINAL data.
Per-scheme detection rates are computed on the INJECTED data against the ground truth.
The pipeline takes `--dataset original|injected`. The frontend shows the **injected** run.

---

## 6. ML, graph, and fusion

### Provider features (`src/features.py`, computed in DuckDB SQL)
Claims count (IP/OP), unique beneficiaries, claims per beneficiary; mean/median/max/total
reimbursement (IP/OP); mean length of stay (IP); mean number of diagnosis and procedure codes per
claim; unique attending physicians; % of beneficiaries with ≥ 4 chronic conditions; mean patient age;
**peer ratios** (provider value ÷ median of providers in the same State, with an overall fallback);
rule-hit counts and rates from Layer 1.

### Graph (`src/graph.py`)
- Bipartite provider–beneficiary edges → **provider–provider** graph, weight = shared beneficiaries
  (keep edges with weight ≥ 2 to control size). Also connect providers that share attending physicians.
- **Suspicious links:** for each pair, compare shared patients with the number expected from the
  counties their patients live in. Keep a link if its chance is below 10^-5 and it is ≥ 2× expected
  (tested with `scripts/ring_benchmark.py`).
- Features per provider: degree, weighted degree, PageRank, Louvain community id, community size,
  ring score, shared-patient ratio, **fraud-neighbour ratio** (computed from TRAINING-fold labels only, to avoid leakage).
- **Suspected rings:** Louvain on the suspicious links only, groups of 3–30 providers.
  Ring score: density × mean shared weight (0 outside rings); it orders the Rings lane.
  Regional Louvain communities on all links are kept for context and colours only.
- Export a subgraph for the UI: top 15 suspicious communities plus the ring, **≤ 400 nodes**.

### Models (`src/models.py`)
- **Stratified split BY PROVIDER** (80/20, seed 42). Explain in the interview notes why we split by provider.
- XGBoost with default parameters, `scale_pos_weight = neg/pos`. Isolation Forest (default) for an anomaly score.
- Metrics: PR-AUC, ROC-AUC, recall, precision@50, precision@100. **Don't headline accuracy.**
- **Ablation:** (a) billing features only, (b) + rule features, (c) + rule + graph features.
  Save to `ablation.json`.
- SHAP (TreeExplainer) for the top 3 features per provider, written as human-readable reason text
  (e.g. "Avg inpatient reimbursement is 4.1× state peers").

### Fusion (`src/fusion.py`)
Three separate lanes. Nothing is blended and there are no minimum scores.
- **Risk ranking:** `risk = 100 * calibrated xgb_prob`. One increasing Platt curve, fitted on the
  ORIGINAL data's out-of-fold scores, is used for both datasets. The order and PR-AUC must equal
  XGBoost alone.
- **Rule violations:** providers with ≥ 1 high-severity rule hit, sorted by high-severity hits,
  then all hits. In practice these claims would be auto-denied one by one.
- **Rings:** members of suspected rings, grouped by ring, sorted by overlap strength.
- Badges on every row: rule violation, ring, "Unusual billing" (top 5% anomaly score).
  Badges add no points. (Rule and graph features are still model inputs.)
- Tiers: High ≥ 70, Medium 40–70, Low < 40
- Reason codes for each provider: rule IDs + SHAP reasons + graph reasons

`src/pipeline.py` runs everything: `--all`, `--sample`, `--dataset`, and individual stages.

---

## 7. Frontend (demo website) — no build step

**Stack:** plain HTML + vanilla JS + Tailwind CSS + Chart.js + vis-network.
**Download these libraries into `frontend/vendor/`** (no CDN at runtime, because hackathon
Wi-Fi is unreliable). The pages read precomputed JSON from `frontend/data/`.

**Backend:** a tiny FastAPI app `app.py` that serves `frontend/` as static files and has
`POST /api/feedback` and `GET /api/feedback` (writes and reads `data/feedback.csv`).
Run it with `uvicorn app:app --reload`. Nothing else in the backend; all scoring is precomputed.

**JSON contract** (written by `src/export_frontend.py`):
- `summary.json`: KPIs (providers scanned, claims scanned, flagged count by tier, $ at risk,
  per-scheme counts, per-scheme detection rates on injected data)
- `providers.json`: list for the queue (id, risk, tier, status, top_reason, schemes[], rule_hits,
  high_hits, violations, badges[], ring, community)
- `rings.json`: rings with members and overlap strength
- `results.json`: honest results on the original data (money-only baseline, tiers, fraud in Low)
- `providers/<id>.json` for the top 500 providers by risk + everyone in the other two lanes: full detail
  (features vs peer median, SHAP top features, rule hits with sample claims, graph stats, neighbours)
- `network.json`: nodes (id, community, risk, flagged, label) and edges (from, to, weight)
- `ablation.json`, `schemes.json`

**Pages (modern, clean, professional; consistent navbar; responsive; light theme):**
1. `index.html`, **Overview**: hero line, KPI cards, the 5 scheme cards with layer badges
   (Rules / ML / Graph), a simple 3-layer architecture diagram (HTML/SVG), an ablation chart, a
   per-scheme detection-rate chart, the three lanes, and an "Honest results" section.
2. `queue.html`, **Risk queue**: three tabs (Risk ranking by default, Rule violations, Rings);
   sortable, searchable table; filter chips for tier and scheme;
   risk shown as a coloured bar; click a row → provider page.
3. `provider.html?id=...`, **Provider investigation**: risk gauge, status, reason codes grouped by
   layer, SHAP bar chart, "this provider vs peers" chart, rule hits with example claims,
   a mini network of neighbours, and **Confirm fraud / Clear** buttons (POST /api/feedback, then
   show a toast).
4. `network.html`, **Fraud network**: full vis-network graph, coloured by community, flagged nodes
   red with size = risk, a legend, a "Highlight ring" button that focuses on PRV_RING_*, and
   click node → provider page.
5. `feedback.html`, **Investigator decisions**: table of feedback with timestamps (shows the feedback loop).

The UI must load instantly and must not depend on Python running anything heavy.

---

## 8. Phases (stop after each one)

1. **Setup + data:** venv, `requirements.txt`, folders, load CSVs → DuckDB, verify headers and
   counts, a quick EDA printout (label balance, null rates for DOD, etc.)
2. **Injection:** `src/inject.py` + ground truth
3. **Rules:** engine + 6 rules, run on the sample (both datasets), print hits per rule
4. **Features + ML:** features, XGBoost, Isolation Forest, SHAP, metrics — on the sample
5. **Graph:** projection, Louvain, graph features, subgraph export — on the sample
6. **Fusion + pipeline + export:** `src/pipeline.py`, `src/export_frontend.py`, a full end-to-end run on the sample
7. **Colab full run:** bundle + notebook + importer → **ACTION NEEDED box** (Section 2)
8. **Frontend:** all 5 pages + FastAPI. Use the sample outputs until the Colab results arrive.
9. **Polish:** README (problem, 5 schemes, architecture diagram, results table, how to run,
   demo script), a final check that every page works from the full-data outputs.

---

## 9. Folder layout

```
fraud-detection/
├── CLAUDE.md
├── requirements.txt
├── app.py
├── config/settings.py
├── data/ raw/  outputs/  fraud.duckdb  fraud_injected.duckdb  feedback.csv
├── src/ ingest.py inject.py rules.py features.py graph.py models.py fusion.py
│        export_frontend.py pipeline.py
├── scripts/ make_colab_bundle.py import_colab_results.py
├── colab/ run_pipeline.ipynb colab_bundle.zip
├── frontend/ index.html queue.html provider.html network.html feedback.html
│             css/ js/ vendor/ data/
└── README.md
```
