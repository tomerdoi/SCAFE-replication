# Dataset admission record for the SCAFE pivot

Date: 2026-12-07

This record separates dataset availability from fitness for the paper's binary
source-record transfer estimand. Exclusion is not a judgment that a dataset has
no value for other tasks.

## BCCC-SCsVul-2024 — admitted with restrictions

- Local metadata SHA-256:
  `0939d42b6af59481850fc3ea9e46653a2a5772e207d121db995116d51e6e2fe2`
- Local source archive SHA-256:
  `b666a0e6881c6f2286ef4576b7d2dfcb9586206d6d271c24307524ebd989b3b8`
- Role: external automated-label parser-coverage and one-way agreement stress
  test only.
- Safeguards: contract-level OR aggregation, vulnerable/non-vulnerable conflict
  exclusion, content canonicalization, exact SCAFE overlap exclusion, no random
  BCCC split, no archive-path predictor, and no supplied BCCC feature predictor.
- Interpretation: agreement with BCCC labels, not independently verified
  vulnerability or safety truth.

## Real-World Smart Contract Exploit Dataset v3.3 — positive-only role

The release contains 931 incident records, 860 victim pointers, 138 incidents
with linked source metadata, and 78 labelled snippets. Source bodies are not
bundled. Root-cause classes are AI-reviewed rather than human-verified, and the
release has no defensible clean negative population. It is therefore eligible
only for a future permission-safe source-coverage/recall stress test. ROC-AUC,
accuracy, F1, and specificity are prohibited for this cohort. No network
rehydration or third-party source redistribution was performed in this pivot.

## Coriolan/smart-contract-vulnerabilities — excluded from source modeling

The release contains audit-report text rather than a Solidity source benchmark.
It is unsuitable for the current source-record feature matrix and could support
a separate report-language or finding-extraction study.

## darkknight25/Smart_Contract_Vulnerability_Dataset — excluded from primary evidence

The release is described as constructed code examples/PoCs rather than
provenance-bound deployed sources, and its hosted viewer reports malformed JSON.
It is not used as a confirmation cohort. A future synthetic-example study would
need a separate estimand and protocol.
