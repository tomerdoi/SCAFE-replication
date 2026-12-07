# Prespecified Tree-sitter structural pivot protocol

Date frozen: 2026-12-07, before any model outcome using the new fields.

## Question

Does a grammar-derived, compiler-free structural/CFG-proxy representation add
stable held-out ranking information beyond (a) the frozen SCAFE source feature
inventory and (b) the six-feature size/formatting nuisance control?

## Fixed representation

`src/ml/tree_sitter_structural.py` defines all candidate fields from Solidity
grammar constructs. No field is selected, removed, weighted, or renamed using
DIVE or Empirical-Analysis outcomes. Parser recovery/error counts, missing-node
counts, CST depth, and parse status are audit diagnostics and are prohibited as
model inputs because they may encode corpus provenance.

The CFG quantities are explicitly statement-level structural proxies. They do
not claim compiler-equivalent reachability, modifier expansion, inheritance or
dynamic-dispatch resolution, proxy implementation resolution, or Yul data flow.

## Fixed evaluation

- Input: sanitized-v1 canonical SCAFE registry.
- Development corpus: DAppSCAN only.
- Retrospective held-out targets: DIVE and Empirical-Analysis.
- Estimator: Extra Trees, already selected by grouped DAppSCAN development CV.
- Seeds: 42, 43, 44, 45, 46.
- Protocol: existing within-corpus source canonicalization, target-source overlap
  exclusion, cross-training conflict exclusion, and same-label duplicate collapse.
- Primary metric: held-out ROC-AUC; AP is secondary and interpreted against
  prevalence. Fixed 0.5 metrics remain descriptive.
- Feature views: nuisance-only, Tree-sitter-only, frozen SCAFE, nuisance plus
  Tree-sitter, and frozen SCAFE plus Tree-sitter.

## Decision rule

The representation is considered a stable incremental contribution only if the
frozen-SCAFE-plus-Tree-sitter view improves five-seed mean ROC-AUC on both held-
out targets, or improves their unweighted mean without reducing either target
by more than 0.005. Any other pattern is reported as target-dependent. No target
is dropped because of an unfavorable result.

Paired fixed-score record bootstraps are descriptive and do not represent
project, corpus, annotation, training, or temporal uncertainty. Parser-clean
subset comparisons are sensitivity analyses only and cannot replace the full
cohort result.

## New dataset admission

- Real-World Smart Contract Exploit Dataset v3.3: eligible only as a positive-
  only temporal/provenance and source-coverage stress test. It has no defensible
  clean negative population; root-cause labels are not human verified; source is
  linked for only 138 incidents. Report recall/coverage/rank distributions, never
  ROC-AUC, F1, or accuracy as if negatives existed.
- Coriolan/smart-contract-vulnerabilities: audit-report text, not a Solidity
  source benchmark; excluded from model evaluation.
- darkknight25/Smart_Contract_Vulnerability_Dataset: malformed JSON and described
  as code examples rather than provenance-bound deployed source; excluded from
  primary evaluation.
- BCCC-SCsVul-2024: admitted as a large external automated-label cohort for
  parser coverage and one-way transfer from SCAFE-trained models. The dataset is
  not randomly split for a new headline result. Exact normalized-source overlap
  with SCAFE and within-BCCC duplicates must be removed; rows simultaneously
  marked non-vulnerable and vulnerable are excluded; archive/category paths and
  precomputed BCCC features are prohibited as model inputs. Because the labels
  combine existing sources and automated analysis at contract level, results are
  described as agreement with BCCC labels rather than security ground truth.

The exclusions are methodological decisions, not claims that the datasets have
no value for other tasks.
