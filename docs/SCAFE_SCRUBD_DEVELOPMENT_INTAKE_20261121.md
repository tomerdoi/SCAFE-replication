# SCRUBD function-level development intake — 21 November 2026

## Decision

**NO-GO: no SCRUBD development cohort was created and no static, SmartBERT, or
cascade comparison is authorized.**  The 110 recovered functions are traceable
candidates, not eligible training rows.  This decision does not relabel source
claims, create negatives from missing findings, or alter reserved evaluation.

## Versioned result

The reproducible private intake release is:

`scafe_function_dataset_pilot/derivatives/scrubd_development_intake_v1_20261121T2220UTC/`

Its `manifest.json` binds the original delivery, source manifest, reentrancy
and low-level weak-proxy releases, and retained review-provenance links.  It
contains aggregate results and a 110-row hash-only binding table: no function
code, annotation rationale, audit text, or model input is emitted.

The earlier `...T2217UTC` output is retained as a superseded failed accounting
attempt: it used the wrong optional address field for a descriptive proxy count.
It made the same no-go decision but reported zero instead of 47 distinct
recorded-address proxies.  No input, label, eligibility, or category result
changed.

## Source and annotation binding

All 110 candidates agree across the original candidate export, source-target
release, low-level proxy release, and retained review links on:

- source revision `9dba1928d4aea9a5d27014e5f31a8ed0b703f711`;
- exact raw-function hash;
- current code-only model-input hash; and
- claimed label-release path `SCRUBD-CD/data/labels.csv`, SHA-256
  `b642ff45b580466f1c45ce48d42076c90f929498bde6fc07ba2a30a0f3d3e9d7`.

This pins a **claim** about the annotation release.  The exact CSV bytes are not
present in the approved local inputs, so that hash was not independently
verified.  The captured source manifest has no SCRUBD license/reuse-rights
artifact.  This is missing local evidence, not a conclusion that upstream
rights do not exist.

The 110 retained links establish no record-level review/adjudication coverage at
the retained revision.  The candidate metadata has no verified project-family
binding.  It has 47 distinct recorded contract addresses, but an address is not
a project, clone, or independence proof.

## Label-specific intake counts

| Target | Source-proxy candidates | Qualified | Missing evidence | Rejected reserved overlap |
|---|---:|---:|---:|---:|
| Reentrancy susceptibility proxy | 33 (14 positive, 19 negative) | 0 | 77 | 33 |
| Narrow unchecked native-call proxy | 11 (10 positive, 1 negative) | 0 | 99 | 11 |
| Authorization | 0 | 0 | 110 | 0 |

The source-native assessments remain separate: RE is 52 positive / 58 negative;
UX is 39 positive / 32 negative / 39 unknown.  UX is not automatically an
unchecked-call label.  The 33 reentrancy and 11 narrow unchecked-call candidate
rows all carry direct verified reserved-corpus overlap, so none can enter
training or influence reserved evaluation.  The remaining rows lack the exact
source-target observation required for that category; they are unknown, not
negative.

## Required evidence before a development comparison

The smallest next intake, if available without reopening closed searches, must
provide all of the following for a distinct source cohort:

1. exact `labels.csv` bytes matching the pinned hash;
2. an applicable source-and-label reuse-rights record;
3. record-level review/adjudication coverage at the pinned revision;
4. project-family/clone bindings; and
5. a fresh reserved-overlap screen that leaves training rows clear.

Only then can a provisional source-supervised development cohort be frozen.
It must retain source labels as provisional, keep rationales outside model
inputs, and reserve a separate evaluation cohort.  A negative or unavailable
answer to any requirement is a stop condition, not a reason to train on the
current 110 rows.

## Checks

- focused intake regressions: 3 passed;
- original delivery manifest revalidated by the exporter;
- all four 110-row parent releases had exact ID, revision, function-hash, and
  code-input-hash agreement;
- `git diff --check` passed.

No model, tokenizer, SmartBERT weights, LLM, or contract code was loaded,
trained, scored, downloaded, or executed.
