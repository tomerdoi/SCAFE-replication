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

## BCCC external-transfer addendum (frozen before BCCC model outcomes)

The BCCC source archive stores contracts in vulnerability-named nested archives;
the same contract identifier can occur in both a vulnerability archive and the
`NonVulnerable` archive. Archive names and membership are therefore provenance
only and are never read into a feature matrix. The CSV label columns are the
sole label source.

- Training population: the canonicalized union of the labelled DAppSCAN, DIVE,
  and Empirical-Analysis records after the same cross-corpus conflict and
  same-label duplicate policy used by the main evaluation.
- Test population: BCCC rows with exactly one binary status: at least one of
  Classes 01--11, or Class 12, but not both. Rows with neither status, both
  statuses, missing source, conflicting duplicate content, or exact normalized-
  source overlap with any SCAFE record are excluded before scoring.
- Feature views: Tree-sitter-only and the six frozen nuisance fields plus
  Tree-sitter. BCCC's supplied source/AST/ABI/bytecode/opcode fields are not
  model inputs. The six nuisance fields are recomputed from source text using
  the SCAFE definitions.
- Estimator and seeds: Extra Trees with the already frozen configuration and
  seeds 42--46. No threshold, feature, model, or exclusion rule is selected
  from BCCC outcomes. The fixed threshold of 0.5 is descriptive.
- Primary descriptive outputs: ROC-AUC and average precision against BCCC's
  automated binary labels, prediction coverage, parser status, overlap and
  conflict counts. These quantify cross-corpus agreement, not vulnerability
  detection accuracy or independently verified security truth.
- Multi-label class columns are used only for per-class descriptive recall and
  sample counts; they are not predictors. No random BCCC train/test split is
  reported as a headline experiment.

Schema correction recorded before the admissible BCCC rerun: the BCCC CSV is
long-form (111,897 rows but 68,433 archived source IDs). Repeated rows for an ID
encode class membership rather than independent contracts. Label columns are
therefore OR-aggregated by ID before applying the binary-conflict rule. An
initial run that treated differing per-ID rows as conflicts excluded 28,166 IDs
and is retained under an explicitly invalidated artifact directory; none of its
scores is admissible for the paper. This correction follows source/metadata
cardinality and the multi-label schema, not model performance.
