# 🌿 CRABLOX

**Plant Toxicity Prediction Website** — a web-based machine learning tool that predicts the **activity against OXA-23** (a carbapenem-resistant bacterial enzyme) and **toxicity to humans** of chemical compounds found in plants.

Built by **The Science and Technology Education Center (STEC) — Batch of 2027**.

**Research Focus**: Discovering plant-based compounds that can inhibit OXA-23 β-lactamase and restore antibiotic effectiveness, while remaining safe for human use.

---

## ✨ Features

- **Train ML models** — upload CSV/Excel with SMILES + labels, train Random Forest classifiers, view metrics, ROC curves, confusion matrices, and feature importance.
- **Add data to an existing model** — append newly uploaded compounds to a previously trained model; already-known compounds are detected and listed, then the model is retrained on the combined set.
- **Optional robustness checks** — Y-scrambling, exact permutation p-value, bootstrap confidence intervals, repeated scaffold-grouped evaluation, and a leak-free OOF F2 threshold.
- **Applicability domain** — Predict and Rank add max-Tanimoto-to-training and in-domain/identity flags when the selected model has a training manifest.
- **Export test results** — after training, download the held-out **test-set predictions** and a one-row **metrics summary** as CSV (mirrors the students' Colab notebook 1.6a/2.6a).
- **Predict compounds** — upload SMILES and get instant activity & toxicity predictions (downloadable as CSV).
- **Plant search** — enter a plant name; the app looks up its known compounds in the built-in plant database (offline, no API key) and predicts their properties.
- **Rank compounds** — sort candidates by 4 selectable priority formulas: Multiplicative (Activity × Safety), Subtractive, Safety-Weighted, or Weighted (custom importance). The **default Multiplicative** formula matches the reference notebook exactly, and the ranking export reproduces the notebook's `flavonoid_top15_shortlist` column format.
- **Team page** — public page showcasing student members with profiles and pictures.
- **User accounts** — login/registration with **admin approval**, and admin **promote/demote** of other admins.
- **Model ownership** — only the owner (or an admin) can delete a trained model.

### ML pipeline highlights (v4)
- **Scaffold-aware splitting** — generic Bemis–Murcko scaffold groups keep analogues on one side of the train/test split.
- **Probability calibration** — isotonic calibration for both activity and toxicity, with a guard against scores compressing below the 0.5 decision threshold.
- **Train/screen overlap guard** — prediction and ranking reject compounds identical (after desalting) to a selected model's stored training set, instead of presenting recall as prediction.
- **Training-median imputation** — consistent preprocessing at prediction time.
- **Robust descriptor cleaning** — handles RDKit edge cases (SIGFPE protection for BalabanJ/Ipc/AvgIpc).
- **Notebook-aligned** — GridSearchCV with MCC scoring, 217+4 features (RDKit 2026.03).

---

## 🚀 Quick Start

### 1. Install Miniforge + Conda Env (recommended)
```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
source $HOME/miniforge3/bin/activate

conda create -n crablox python=3.10 rdkit=2026.03 -c conda-forge -y
conda activate crablox
pip install -r requirements.txt
```

### 2. Configure (optional)
```bash
cp .env.example .env
# Set SECRET_KEY, ADMIN_USERNAME, ADMIN_PASSWORD, AI_API_KEY
```

### 3. Run
```bash
./run.sh                          # auto-detects conda env
# or
conda activate crablox && python3 app.py
```

---

## 📁 Project Structure

```
botanicaltox/
├── app.py               # Flask web application (main entry)
├── database.py          # SQLite user database & auth helpers
├── extract_features.py  # SMILES → RDKit descriptors + robust cleaning
├── train_common.py      # Shared training/evaluation logic (scaffold-aware, calibrated)
├── train_activity.py    # CLI activity trainer
├── train_toxicity.py    # CLI toxicity trainer
├── predict.py           # CLI prediction
├── evaluate.py          # CLI model evaluation
├── plant_predict.py     # Plant compound lookup
├── ai_explainer.py      # Optional AI explanation of results
├── requirements.txt     # Python dependencies
├── run.sh               # Launcher (conda env first, then venv)
├── CHANGELOG_2026-08-16.md   # Change log / tracing
├── DEPLOYMENT.md        # Deployment guide
├── USER_GUIDE.md        # Detailed user guide
├── models/              # Trained .pkl models + owners.json
├── templates/           # HTML templates
└── datasets/            # Sample CSV/Excel datasets
```

---

## 📊 Input CSV Format (unchanged)

| Purpose | Required columns | Optional |
|---------|------------------|----------|
| **Training** | `Smiles` + `Activity_Label` and/or `Toxicity_Label` (or a custom label column) | `Compound_ID` |
| **Prediction** | `Smiles` (auto-detected) | `Compound_ID`, `Name` |

Example training rows:

| Compound_ID | Smiles | Activity_Label | Toxicity_Label |
|-------------|--------|:--------------:|:--------------:|
| CMP001 | CCO | 1 | 0 |
| CMP002 | CCCC | 1 | 1 |

---

## 📊 Student Research Datasets (`datasets/`)

These are the actual datasets used by the STEC research notebook (`CRABLOX_Colab_Complete_Pipeline.ipynb`) — upload them directly in the **Train** page to reproduce the study's models:

| File | Contents |
|------|----------|
| `toxicity_compounds.csv` | 1,156 FDA drug records (DILIst) — `Compound_ID, Smiles, Toxicity_Label` |
| `_ACTIVITY__105_COMPOUNDS_FINAL_TRAINING.csv` | 105 compounds (30 active / 75 inactive) against OXA-family β-lactamases |
| `prediction_compounds.xlsx` | 289-row flavonoid screening library (`Compound_ID, Smiles`) |

After training on these, run a prediction on `prediction_compounds.xlsx` and open the **Rank** page. With both models trained, download `ranking_top15.csv` for the notebook-compatible top-15 shortlist (or `ranking.csv` for the full ranked library).

---

## 🔐 Access Control

| Action | Guest | User | Admin |
|--------|:-----:|:----:|:-----:|
| View home / team pages | ✅ | ✅ | ✅ |
| Train / Predict / Plant / Rank | ❌ | ✅ | ✅ |
| Approve / reject users | ❌ | ❌ | ✅ |
| Promote / demote admins | ❌ | ❌ | ✅ |
| Delete any model | ❌ | ❌ | ✅ |
| Delete own model | ❌ | ✅ | ✅ |

---

## 🔄 Notebook → App Pipeline (feature/pipeline-alignment)

The reference pipeline lives in `CRABLOX_Colab_Complete_Pipeline.ipynb` — a Colab notebook that trains Random Forest models on molecular descriptors, evaluates them, and ranks compounds by a priority score. This branch aligns the Flask web app so its training pipeline matches the notebook step-by-step.

### What the notebook does

| Step | Notebook code | What it does |
|------|--------------|--------------|
| 1 | `CalcDescriptors(mols, desc_list)` | Computes 217 molecular descriptors via RDKit 2026.03 |
| 2 | `wiener_index(mol)`, `zagreb_indices(mol)`, `BalabanJ` | Adds 4 topological indices (**Wiener, Zagreb1, Zagreb2, Balaban_RDKit**) → 221 features total. These column names match the ranking-output columns exactly |
| 3 | `StratifiedGroupKFold` / `GroupShuffleSplit` | Scaffold-aware train/test split using generic Bemis–Murcko scaffold groups — analogues never leak across splits |
| 4 | `GridSearchCV(..., scoring= MCC)` | Hyperparameter search optimizing Matthews Correlation Coefficient (not accuracy or AUC) |
| 5 | `CalibratedClassifierCV` (isotonic for both models) | Calibrates prediction probabilities so scores keep their range and are comparable across models |
| 6 | `Priority = Activity_Score × (1 − Toxicity_Score)` | Ranks compounds — high activity + low toxicity = top priority |

### What we changed in the app to match

| App file | Change | Why |
|----------|--------|-----|
| `extract_features.py` | `compute_topological_indices()` now returns the 4 notebook-aligned columns **Wiener, Zagreb1, Zagreb2, Balaban_RDKit** (added `balaban_index()` with SIGFPE protection, reused `_largest_fragment()`); added Ipc/AvgIpc SIGFPE protection | The training pipeline now actually includes Balaban (it previously only listed "BalabanJ" but never computed it), and the topo column names match the ranking route exactly so trained models align with ranking input |
| `train_common.py` | Switched from `RandomizedSearchCV(ROC-AUC)` to `GridSearchCV(MCC)`, added task-specific param grids; both tasks use isotonic calibration per the students' ver3.1 notebook | Notebook uses MCC scoring; sigmoid on the small activity set compressed every score below 0.5, so the notebook moved to isotonic |
| `extract_features.py` | `scaffold_id()` now returns a generic Bemis–Murcko scaffold (acyclic fallback) instead of the InChIKey constitution block | The InChIKey rule gave ~1 group per compound (1,156 groups / 1,156 toxicity rows), so grouped splitting behaved like random splitting; Murcko groups give 593 groups on the same data |
| `app.py` | Train/screen overlap guard on Predict and Rank, plus a calibration-compression guard after training | Notebook asserts the screening library is disjoint from training and that calibration does not push all scores below 0.5 |
| `train_common.py` | `load_features_and_labels()` now returns 4-tuple `(X, y, descriptor_cols, impute_medians)` with median imputation + drop cols >5% NaN | Matches notebook's preprocessing: impute with training medians, drop unstable descriptors |
| `run.sh` | Prefers conda env `~/miniforge3/envs/crablox/` over pip venv | Both current conda-forge and PyPI `rdkit` provide the 2026.x descriptor set; conda is used first for parity with the reference notebook (legacy `rdkit-pypi` must be avoided) |
| `app.py` | Training routes unpack 4-tuple, pass `task=` to `train_random_forest()` | Wires up the new calibration and param grid logic per task |
| `app.py` | Train route validates labels **before** training: requires binary `{0,1}` with **both** classes present (single-class is rejected with an explanation), warns on missing/blank labels and severe class imbalance | Prevents silently training broken models that later crash ranking (e.g. the "Toxicity score" error from a single-class model) |

### Verification

After these changes, training on the notebook's own data (`datasets/_ACTIVITY__105_COMPOUNDS_FINAL_TRAINING.csv` and `datasets/toxicity_compounds.csv`) produces ranked results with **Spearman rank correlation ≈ 0.90** against the notebook's output. The remaining ~10% gap comes from non-determinism in the cross-validation splits (GroupShuffleSplit has inherent randomness).

Top compound in both: `445881` — confirmed matching.

### Ranking output matches the notebook shortlist

With both an activity and a toxicity model trained, the **Rank** page produces two downloadable CSVs that mirror the notebook's shortlist format (`flavonoid_top15_shortlist (2).csv`):

- `ranking.csv` — full ranked library (all compounds)
- `ranking_top15.csv` — top 15 by priority score (notebook shortlist format)

Both use the notebook's exact column order:

`Rank, Compound_ID, Smiles, Wiener, Zagreb1, Zagreb2, Balaban_RDKit, activity_score, Activity_Predicted_Label, toxicity_score, Toxicity_Predicted_Label, safety_score, priority_score`

The four selectable ranking formulas:

| Formula | Computation | In notebook? |
|---------|-------------|--------------|
| **Multiplicative** (default) | `Activity × (1 − Toxicity)` | ✅ Yes — the notebook's formula |
| Subtractive | `Activity − Toxicity` | ❌ App-only |
| Safety-Weighted | `Activity × (1 − Toxicity²)` | ❌ App-only |
| Weighted | `w₁·Activity + w₂·Safety` | ❌ App-only |

The **Multiplicative** option is identical to the notebook (`priority_score = activity_score × (1 − toxicity_score)`), so selecting it (the default) reproduces the notebook's ranking logic. Scores are exported at full precision (the notebook does not round), and `Source_File` is appended as a trailing column for multi-file uploads.

---

## 📚 Documentation

- **`USER_GUIDE.md`** — full how-to for students
- **`DEPLOYMENT.md`** — setup on a fresh machine / production
- **`CHANGELOG_2026-08-16.md`** — record of changes from the original "Drug AI" app
- **`models/README.md`** — trained model conventions

---

## ⚙️ Performance on Small Servers

Training runs in a background thread, so long jobs no longer hit the gunicorn
request timeout. Descriptor extraction is batched (molecules are parsed and
discarded a batch at a time), which keeps the per-molecule memory overhead
bounded; the final feature matrix still scales with the number of rows. On a
single-vCPU / 2 GB host, set:

| Env var | Default | Purpose |
|---------|---------|---------|
| `CRABLOX_TRAIN_JOBS` | `min(2, CPU cores)` | scikit-learn joblib processes; auto-clamped to the core count |
| `CRABLOX_DESC_BATCH_SIZE` | `1000` | Molecules per RDKit batch (lower = less peak RAM) |
| `CRABLOX_TUNE_MAX_ROWS` | `20000` (≤2 cores) / `100000` (>2 cores); `0` = no subsample | Above this many training rows, hyper-parameter search uses a stratified subsample (the final model still trains on all rows) |
| `CRABLOX_Y_SCRAMBLES` | `20` | Y-scrambling runs in robustness checks |
| `CRABLOX_PERMUTATIONS` | `200` | Permutation-test runs (notebook uses 1,000; raise if you can afford it) |
| `CRABLOX_BOOTSTRAPS` | `500` | Bootstrap resamples for 95% CIs (notebook uses 2,000) |
| `CRABLOX_REPEATS` | `20` | Repeated scaffold-grouped splits for the activity model |

See `DEPLOYMENT.md` §2.1/§4.1. Large datasets also need CPU time: descriptor
extraction and random-forest tuning are inherently slow on one core.

---

## ⚠️ Notes

- Predictions are **computational** — always validate with experimental testing.
- The AI explainer is optional; if no API key is set (or the network is unavailable) it is disabled gracefully.

---

© 2026 CRABLOX — Plant Toxicity Prediction. All Rights Reserved by The Science and Technology Education Center (STEC), Batch of 2027.
