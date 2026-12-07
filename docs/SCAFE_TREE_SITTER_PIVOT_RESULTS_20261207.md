# SCAFE Tree-sitter and BCCC pivot results

Date: 2026-12-07

## Scientific outcome

The pivot supports a corpus- and label-shift measurement paper, not a claim of
a new validated vulnerability detector.

- Adding the frozen 40-field Tree-sitter view to the 244-field SCAFE view changes
  five-seed mean ROC-AUC from 0.523093 to 0.525678 on DIVE and from 0.581612 to
  0.585625 on Empirical-Analysis. Both increments are positive, so the frozen
  stability rule passes. The absolute effects remain small.
- Fixed-score paired record-bootstrap ROC-AUC increments are 0.002710
  [0.001305, 0.004161] on DIVE and 0.004290 [0.002088, 0.006752] on
  Empirical-Analysis. These intervals omit project, corpus, training, annotation,
  and temporal uncertainty.
- Tree-sitter clean-parse rates are 99.64% on DAppSCAN, 99.97% on DIVE, and
  93.81% on Empirical-Analysis. Parser diagnostics are not predictors.
- On parser-clean target records only, frozen SCAFE plus Tree-sitter retains
  ROC-AUC increments of 0.002582 on DIVE and 0.004638 on Empirical-Analysis.
- BCCC's 111,897 long-form rows aggregate to 68,433 source IDs. Frozen admission
  excludes 766 vulnerable/non-vulnerable conflicts, 2,502 rows in conflicting
  duplicate-content groups, 654 same-label copies, and 7,897 exact normalized-
  source overlaps with SCAFE. The admitted cohort has 56,614 contracts: 36,360
  positive and 20,254 negative under BCCC's automated labels.
- One-way SCAFE-to-BCCC agreement is below chance: Tree-sitter-only ROC-AUC
  0.401852 and AP 0.567718; nuisance-plus-Tree-sitter ROC-AUC 0.402470 and AP
  0.568471. BCCC prevalence is 0.642. These values measure agreement with an
  automated labeling system, not independently verified security accuracy.
- On the 45,256 clean BCCC records, Tree-sitter-only ROC-AUC is 0.417168 and AP
  is 0.493943 against prevalence 0.552678. Recovery-mode records therefore do
  not explain the below-chance external ordering.

## Invalidated attempt

The first BCCC loader treated differing long-form rows for the same contract ID
as contradictory label vectors. Cardinality evidence (111,897 metadata rows but
68,433 archived IDs) showed that rows encode multi-label membership. That run
excluded 28,166 IDs and is invalid. It is preserved in the explicitly named
invalidated directory and is not used in the manuscript. The corrected loader
OR-aggregates the eleven vulnerability columns by contract ID before applying
the binary-conflict rule.

## Claim boundary

The defensible contribution is the demonstrated separation of three properties:

1. high compiler-free syntax observation coverage;
2. a small prespecified retrospective ranking increment; and
3. failure to transport that ordering to a large, separately labeled cohort.

The work does not establish compiler-equivalent CFGs, causal vulnerability
semantics, calibrated risk, operational review benefit, or Q1/Q2 acceptance.
The revised manuscript is suitable for mentor iteration and venue-specific
positioning as an empirical software-engineering/security measurement study.
