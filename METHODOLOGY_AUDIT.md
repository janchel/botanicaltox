# Methodology audit — `newmethodology_november.ipynb` vs the web app

Branch: `methodology-notebook-review` (from `1vcpu-tuning`)
Notebook: `newmethodology_november.ipynb` (CRABLOX “ver3” + ver3.1 patch)
App code reviewed: `extract_features.py`, `train_common.py`, `app.py` (`run_training_job`, ranking), `templates/landing.html`.

## Implementation status

**Phase 1 implemented on `methodology-notebook-review`** (scaffold rule,
activity isotonic calibration + compression guard, train/screen overlap guard,
documentation). **Phase 2 implemented as well**: extended metric set (balanced
accuracy, specificity, F2, Cohen's kappa, PR-AUC, confusion counts), an optional
robustness pipeline (Y-scrambling, permutation p-value, bootstrap CIs, repeated
grouped CV, leak-free OOF F2 threshold), and AD-lite columns (max Tanimoto,
in-domain flag, identity flag) on Predict/Rank.

Still deferred: leverage/Williams plot, k-NN and RF-disagreement AD rules, the
4-rule consensus AD table, reference-inhibitor comparison, ablation/ECFP4
representation studies, and swapping in the notebook's dataset files (not
present in this repository). The notebook's own dataset files are not in this
repository, so the bundled app datasets were not swapped; the app remains
upload-based and the audit's dataset caveat still applies.

## Verdict

**Not the same pipeline.** The app reproduces the *core* Random Forest recipe
(randomized-search-equivalent grid over MCC, scaffold-grouped split, median
imputation, 217 RDKit + 4 topological features, calibration, priority ranking),
but the notebook changes scientifically important parts of that recipe and adds
a full verification layer the app does not have.

The single most important mismatch is **scaffold grouping**: the notebook uses a
generic Bemis–Murcko scaffold, while the app still uses the first block of the
InChIKey. The notebook explicitly documents that the InChIKey rule created
~1 group per compound on the activity data, so grouped splitting behaved like a
random split and overstated MCC by about +0.26.

## What matches

| Step | Notebook | Web app | Notes |
|---|---|---|---|
| Random Forest | `RandomForestClassifier(class_weight="balanced")` | same | `train_common.py` |
| Hyper-parameter grid (toxicity) | `n_estimators [200,300]`, `max_depth [8,10,12]`, `min_samples_leaf [4,8]`, `max_features ["sqrt"]` | identical | app also fixes `class_weight="balanced"` |
| Hyper-parameter grid (activity) | `[200,300]`, `[6,8,10]`, `[3,5,8]`, `sqrt` | identical | |
| Model selection | manual `ParameterGrid`, mean MCC over `StratifiedGroupKFold(5, shuffle, seed=42)` | `GridSearchCV`, same MCC/folds/seed | equivalent search |
| Train/test split | `GroupShuffleSplit(1, test_size=0.2, random_state=42)` | same | app auto-adapts folds for tiny classes |
| Cleaning | inf→NaN; mask `abs(x)>1e10`; drop cols >5% NaN; median impute | same, plus a redundant final clip | `clean_descriptor_matrix` |
| Topological columns | `Wiener, Zagreb1, Zagreb2, Balaban_RDKit` | same names | Wiener/Zagreb formulas equivalent (unordered-pair sum vs half full distance-matrix sum) |
| Toxicity calibration | isotonic, cv=5 | isotonic | |
| Priority ranking | `safety = 1 − toxicity`; `priority = activity × safety`; labels at `>=0.5` | same | app ranking route |
| Ranking export columns | Rank, Compound_ID, Smiles, 4 topo, activity_score, Activity_Predicted_Label, toxicity_score, Toxicity_Predicted_Label, safety_score, priority_score | same (+ `Source_File` when multi-file) | |
| Prediction-time feature alignment | reindex to model columns, training medians | `align_features_for_model`, same | |

## Material differences

| # | Item | Notebook (ver3.1) | Web app | Impact |
|---|---|---|---|---|
| 1 | Scaffold group | Generic Bemis–Murcko (`MurckoScaffold.MakeScaffoldGeneric`), 43 groups / 147 activity compounds; acyclic fallback | First block of InChIKey (`extract_features.py:scaffold_id`) | **High** — measured on the app’s bundled data: activity 105 compounds → **98 InChIKey groups vs 27 Murcko groups**; toxicity 1156 compounds → **1156 vs 593**. The app’s “scaffold-aware” split is therefore close to a random split and can leak near-duplicates across train/test |
| 2 | Activity calibration | **isotonic** (`ACT_CALIB_METHOD`), with a guard against scores compressing below 0.5 | **sigmoid** (`train_common.py:428-434`) | **High** — score distributions and thresholded labels/ranking change; notebook reports sigmoid compressed all activity scores to 0.31–0.48 |
| 3 | Train/screen overlap | Hard assertion that training and screening sets are disjoint; parent-smiles comparison after desalting; documented exclusions (fisetin from training, CID 441437 from library) | No overlap guard; user uploads arbitrary CSVs | **High** — leaked compounds would be ranked as “predictions” and dominate Top 15 |
| 4 | Data files | `toxicitydataset_1156.csv`, `activitydataset_138.csv` (147 rows after exclusions), `screeningdataset_261.xlsx` (260 after exclusions) | bundled `toxicity_compounds.csv` (1156), `_ACTIVITY__105...csv` (105), `prediction_compounds.xlsx` (289) | **High** for reproducibility — results are not from the same datasets |
| 5 | Extra metrics | accuracy, balanced accuracy, precision, recall/sensitivity, specificity, F1, F2, MCC, ROC-AUC, PR-AUC/average precision, Cohen’s kappa, confusion matrix, CV MCC, n_train/n_test, TP/TN/FP/FN | accuracy, ROC-AUC, precision, recall, F1, MCC (`train_common.evaluate_model`) | **Medium** — app under-reports the notebook’s required metrics |
| 6 | Sanity checks | Y-scrambling (20 runs, both models), exact permutation test (1,000, activity), bootstrap 95% CI (2,000, activity), repeated scaffold-grouped evaluation (20 repeats) | none | **Medium/High** — no evidence the app’s single split isn’t lucky |
| 7 | Decision threshold | default 0.5 plus F2-optimized; leak-free threshold derived from training OOF probabilities only | fixed 0.5 only | **Medium** — activity labels depend on threshold choice; app has no recall-prioritized option |
| 8 | Applicability domain | Tanimoto/ECFP4 similarity to training, leverage (PCA Williams plot), k-NN distance, RF tree-disagreement, 4-rule consensus, identity/leak flag | none | **Medium** — app can’t tell users which predictions are extrapolations |
| 9 | Reference inhibitor | Durlobactam scored with the same pipeline and compared with Top 15 | none | **Low/Medium** — useful benchmark, not core computation |
| 10 | Ablation / representation | topological-only vs standard-only vs combined; ECFP4 vs descriptors vs both (Murcko-grouped CV) | none | **Low** — research analysis, not needed for app predictions |
| 11 | Balaban index | computed on the full input molecule | computed on largest fragment | **Low** — differs only for multi-component/salt SMILES |
| 12 | Cleaning final clip | not applied | clips to ±1e10 | **Low** — values already masked, so numerically redundant |
| 13 | Calibration folds (activity) | `cv=n_splits` (adaptive) | `cal_folds = min(5, n_train)` | **Low** — small-data edge cases |
| 14 | Descriptor-count copy | 217 RDKit + 4 topo = 221 | code computes 221, but landing page now says “204 standard + 4 = 208 … Hepatotoxicity 215 + 4 = 219” | **Content bug** — page contradicts both code and notebook; needs product decision |

## Notebook-only validation/outputs not in the app

- `toxicity_yscramble_results.csv`, `activity_yscramble_results.csv`
- `activity_permutation_1000.csv` and exact empirical p-value
- `CRABLOX_Activity_Repeated_Evaluation.csv` (20 scaffold-grouped repeats)
- `CRABLOX_Activity_Threshold_Comparison.csv` and leak-free variant
- `CRABLOX_Applicability_Domain.csv` + consensus AD table/parameters
- `CRABLOX_representation_comparison.csv` and `topological_ablation_results.csv`
- `CRABLOX_Flavonoid_Descriptors.csv`, `CRABLOX_Virtual_Screening_Results.csv`,
  `CRABLOX_Top15_Candidates.csv`, SOP answer matrix, quality checklist
- PR curves, permutation importance, Williams plot, AD histogram
- Documented exclusions and flavonoid-core review flags

## App-only engineering (does not change model math)

Batched descriptor extraction, in-place memory tuning for 1-vCPU hosts,
background jobs with progress/interrupt detection, per-model training manifests
and append-with-duplicate-detection, web upload/validation, landing page.

## Recommended work plan (not implemented yet)

1. **High priority — model validity**
   - Replace app `scaffold_id` with generic Bemis–Murcko scaffold (acyclic fallback), keeping the function name/API.
   - Switch activity calibration to isotonic and add the notebook’s calibration guard.
   - Add a train/screen overlap check (parent SMILES after desalting) and a clear warning/error before ranking/prediction; optionally an identity flag.
   - Update bundled datasets to the notebook’s versions (or explicitly document that app users upload their own).
2. **Medium priority — reporting**
   - Extend `evaluate_model` to emit balanced accuracy, specificity, F2, Cohen’s kappa, PR-AUC/average precision, and confusion counts.
   - Add optional robustness checks (Y-scrambling, repeated grouped CV, permutation p-value, bootstrap CI) as job outputs.
   - Add an activity decision-threshold option (0.5 default + leak-free OOF F2 threshold).
3. **Medium priority — prediction trust**
   - Add applicability-domain columns (max Tanimoto to training, leverage, k-NN, RF disagreement) and flag identical training compounds.
4. **Low priority — research extras**
   - Ablation and ECFP4 representation comparison, reference-inhibitor comparison, full export set.
5. **Content**
   - Reconcile the landing-page descriptor count with what the code actually computes (221 with current RDKit), or implement per-task descriptor subsets if 204/215 are intentional.

## How to verify quickly

- Scaffold rule: compare `Chem.MolToInchiKey(mol).split('-')[0]` vs
  `MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))`
  on `datasets/_ACTIVITY__105_COMPOUNDS_FINAL_TRAINING.csv` and count groups.
- Calibration: train activity with sigmoid vs isotonic and compare test probability range and predicted-active count.
- Overlap: desalt both CSVs to parent SMILES and intersect activity training vs screening library.
- Metrics: run notebook cells 28/57 vs `train_common.evaluate_model` outputs.
