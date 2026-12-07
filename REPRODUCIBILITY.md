# Current bounded aggregate review candidate — 17 November 2026

The current package builder exports canonical sanitized-v1 aggregate evidence,
minimal metadata projections and the complete literal manuscript dependency closure.
It refuses existing output directories and excludes raw sources/reports, per-record
prediction/label/ID exports, matrices, checkpoints, histories and private ledgers.
Existing manuscript attribution illustrations are retained: the candidate is not
case-free, and those illustrated outputs still require distribution review.

```bash
python3 scripts/build_anonymous_artifact.py \
  --output /absolute/new/local-review-candidate \
  --local-extraction-evidence /authorized/local/structural_numeric_evidence.json
cd /absolute/new/local-review-candidate/sc_review
python3 scripts/validate_experiment_integrity.py
python3 scripts/validate_submission_artifacts.py
cd ../local_extraction
python3 verify.py
```

Use the already available pinned pandas environment. No install, source retrieval,
training or model download is required by these evidence checks. The fixed numeric
slice SHA-256 is `720f1d86a195cfc5cb623877c9427ca544bc7a58406641b4d2473c26635293be`.
SOURCE_LINEAGE.json records original and projected hashes; all release/source-use
eligibility flags remain false. See docs/SCAFE_AGGREGATE_REVIEW_PACKAGE_20261117.md
for the scope and distribution matrix. This is not a full training replication.

The commands below document the historical contract-level experiments. They do not
authorize rerunning held source-use routes, new function-model training on reserved
DAppSCAN, installations, downloads, or adaptation of evaluation cohorts. Current
rights, permissions, resources and protocol gates still apply.

# SCAFE submission reproduction

Run commands from the repository root after:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/rebuild_sanitized_unified_eval.py --workers 8
```

All submission-critical full-corpus experiments use
`data/derived/sanitized_v1/unified_contract_eval_scored.csv`.

## Primary development and LODO

```bash
python3 scripts/run_scafe_within_corpus_cv.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output data/derived/sanitized_v1/ml_results/primary_development \
  --datasets DAppSCAN --models rf et hgb xgb \
  --seeds 42 43 44 45 46 --folds 5

python3 scripts/run_scafe_repeated_lodo.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output-dir data/derived/sanitized_v1/ml_results/primary_lodo \
  --datasets DAppSCAN DIVE Empirical-Analysis \
  --models et --seeds 42 43 44 45 46

python3 scripts/bootstrap_primary_lodo.py \
  --predictions data/derived/sanitized_v1/ml_results/primary_lodo/scafe_repeated_lodo_predictions.csv \
  --output data/derived/sanitized_v1/ml_results/primary_lodo/primary_record_bootstrap.csv
```

## Controls and diagnostics

```bash
python3 scripts/run_scafe_nuisance_baseline.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output-dir data/derived/sanitized_v1/ml_results/nuisance_baseline \
  --model et --seeds 42 43 44 45 46

python3 scripts/run_scafe_feature_ablations.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output-dir data/derived/sanitized_v1/ml_results/feature_ablations \
  --models et --seed 42

python3 scripts/run_scafe_repeated_lodo.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output-dir data/derived/sanitized_v1/ml_results/lexical_extension \
  --datasets DAppSCAN DIVE Empirical-Analysis \
  --models et --seeds 42 43 44 45 46 --include-semantic

python3 scripts/run_scafe_label_sensitivity.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output-dir data/derived/sanitized_v1/ml_results/label_sensitivity \
  --models et --seed 42

python3 scripts/run_fold_consistent_shap.py \
  --input data/derived/sanitized_v1/unified_contract_eval_scored.csv \
  --output-dir data/derived/sanitized_v1/shap_results/primary \
  --paper-figures ../sc_risk_score_overleaf/figures --model et
```

## Frozen sampled comparisons

The neural commands are resumable: checkpoints are accepted only when model
configuration, sanitization version, identities, labels, and split hashes
match.

```bash
python3 scripts/build_sampled_experiment_campaign.py \
  --dataset DAppSCAN --sample-size 1500 --seed 42 --folds 5

python3 scripts/run_scafe_within_corpus_cv.py \
  --input data/derived/sanitized_v1/sampled_campaign_v1/scored_sample.csv \
  --output data/derived/sanitized_v1/ml_results/sampled_campaign_v1/scafe_et \
  --datasets DAppSCAN --models et --seeds 42 --folds 5

python3 scripts/run_dl_within_corpus_cv.py \
  --input data/derived/sanitized_v1/sampled_campaign_v1/scored_sample.csv \
  --datasets DAppSCAN --models textcnn bilstm codebert unixcoder \
  --seeds 42 --folds 5 --epochs 10 --patience 3 \
  --batch-size 16 --device mps --resume

python3 scripts/build_sampled_lodo_campaign.py \
  --datasets DAppSCAN DIVE Empirical-Analysis \
  --sample-size 500 --seed 42

python3 scripts/run_scafe_repeated_lodo.py \
  --input data/derived/sanitized_v1/sampled_lodo_campaign_v1/scored_sample.csv \
  --output-dir data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/scafe_et \
  --datasets DAppSCAN DIVE Empirical-Analysis --models et --seeds 42

python3 -m src.ml.fair_baseline_eval \
  --input-csv data/derived/sanitized_v1/sampled_lodo_campaign_v1/scored_sample.csv \
  --datasets DAppSCAN,DIVE,Empirical-Analysis \
  --models textcnn,bilstm,codebert,unixcoder \
  --seeds 42 --epochs 10 --patience 3 --batch-size 16 \
  --device mps --resume \
  --output-csv data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/dl/predictions.csv \
  --metrics-csv data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/dl/metrics.csv \
  --metadata-json data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/dl/protocol.json \
  --checkpoint-dir data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/dl/checkpoints

python3 scripts/run_sampled_prediction_ensembles_v2.py develop \
  --within-scafe data/derived/sanitized_v1/ml_results/sampled_campaign_v1/scafe_et/scafe_within_corpus_predictions.csv \
  --within-dl data/derived/sanitized_v1/ml_results/sampled_campaign_v1/dl/dl_within_corpus_oof_predictions.csv \
  --output-dir data/derived/sanitized_v1/ml_results/sampled_ensemble \
  --scafe-model et

python3 scripts/run_sampled_prediction_ensembles_v2.py evaluate \
  --lock data/derived/sanitized_v1/ml_results/sampled_ensemble/ensemble_lock.json \
  --external-scafe data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/scafe_et/scafe_repeated_lodo_predictions.csv \
  --external-dl data/derived/sanitized_v1/ml_results/sampled_lodo_campaign_v1/dl/predictions.csv \
  --output-dir data/derived/sanitized_v1/ml_results/sampled_ensemble
```

## Validation

```bash
python3 scripts/validate_experiment_integrity.py
python3 scripts/validate_submission_artifacts.py
python3 -m pytest -q
```

## Prespecified Tree-sitter and BCCC pivot — 7 December 2026

The primary frozen protocol is
`docs/SCAFE_TREE_SITTER_PRIMARY_FROZEN_20261207.md`. The BCCC addendum and the
documented long-form schema correction are in
`docs/SCAFE_TREE_SITTER_PIVOT_PROTOCOL_20261207.md`.

```bash
python3 scripts/run_tree_sitter_pivot.py \
  --workers 8 --bootstrap-repetitions 2000 \
  --output-dir data/derived/tree_sitter_pivot

python3 scripts/run_bccc_external_transfer.py \
  --workers 8 --reuse-features

python3 scripts/analyze_tree_sitter_clean_sensitivity.py

python3 -m pytest -q \
  tests/test_tree_sitter_structural.py tests/test_bccc.py
```

The BCCC runner reads only `ID` and the twelve label columns from the supplied
CSV and recomputes every predictor from source. Vulnerability-named archive
paths, supplied feature columns, parser diagnostics, and source text are absent
from model matrices and exported feature caches. The invalidated pre-aggregation
run is retained under
`data/derived/tree_sitter_pivot/bccc_external_invalidated_preaggregation_20261207/`.
It is audit evidence only and must not be reported as a result.


## Fixed-score paired nuisance diagnostic — 17 November 2026

With the already retained authorized prediction caches and existing environment:

```bash
python3 scripts/paired_nuisance.py --root . --output /new/authorized/local/paired-result
```

This reads only target outcomes for DIVE and Empirical-Analysis, validates exact
identity/seed/label matching, and runs 1,000 paired iid-record draws at fixed seed 20261117.
It performs no source acquisition, fitting or selection. The output is aggregate
retrospective diagnostic evidence, not independent label truth or confirmation.
Mean-probability metrics differ from mean per-seed metrics; parser/mean near-tie
roundoff is documented in docs/SCAFE_PAIRED_NUISANCE_20261117.md. An existing output
is refused. Do not use these inspected outcomes to select new models or data.
