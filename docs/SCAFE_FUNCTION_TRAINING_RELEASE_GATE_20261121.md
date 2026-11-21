# Function-level training release gate — 21 November 2026

## Decision

**NO-GO: no populated SCAFE function-level training release was created.**
Creating one from the currently available artifacts would violate the requested
reserved-material exclusion, source-reuse, or category-scope requirements.  This
is not a gold-evaluation blocker: it is a training-input availability and
admission blocker.

The latest unified inventory is 2,392 normalized rows in
`context_metaswap_caller_pair_v1_20261117T1200UTC`, not the older 2,388-row
snapshot.  It records zero training-eligible rows, zero frozen splits, and zero
evaluation-eligible rows.  The inventory remains usable for inspection only; it
is not relabeled or promoted here.

## Source disposition

| Requested source | Local/pinned input | What it could label | Admission result |
|---|---|---|---|
| `sc-ast-injected` | No local bounded copy. The official dataset is about 1.05 GB; its dataset card exposes no dataset reuse licence and the injector repository has no declared repository licence. | Its injection metadata can identify reentrancy and the narrower `unchecked_send` injection site. `access` is not mapped to SCAFE authorization. | **Blocked.** Do not acquire or use the unlicensed release, and do not treat injected labels as authorization labels. |
| Bastet | No local labeled artifact. Its public repository is Apache-2.0, but its labels derive from Code4rena reports. | Potentially source-mapped audit findings after a declared target crosswalk. | **Blocked by the existing C4 source-use hold.** The repository licence does not resolve underlying report/model-use applicability. |
| CoinFabrik | Existing pinned expansion contains 29 source-proxy rows, with nine observed positive cells: six reentrancy/order and three authority-policy. | Reentrancy/order and authority-policy proxy positives only. It has no unchecked-external-call observation and no admitted negatives. | **Not admissible.** Project/clone independence is pending, current source use is static/source-supervision only, and the reserved exclusion protocol makes nonmatches unresolved rather than cleared. |
| EVuLLM | No local pinned copy. The public repository declares CC0-1.0. | A type-agnostic binary `vulnerable`/`safe` label only; it has no three-category function labels. | **Not a category-supervision source.** Its safe functions are assumed-safe controls and must not enter a verified-negative view. Any future use would be a separately flagged weak auxiliary target after source/family/reserved checks. |
| SCRUBD | Rejected rows are retained in the intake record. | None in this release. | **Excluded as required.** The rejected reentrancy and unchecked-call slices have direct reserved overlap and unresolved rights/review/family evidence. |

`sc-ast-injected` is synthetic, and any future admitted subset would be
training-only.  It cannot support the real-project final evaluation.  This
decision does not revive the earlier blanket synthetic-data policy; it applies
the current user-authorized training-only exception only after a source passes
reuse and reserved-exclusion checks.

## Loader and split consequence

The repository's only function-level source batch loader is intentionally
fail-closed:
`scripts/function_partial_supervision.py::load_source_batch` calls
`masked_source_example(..., for_training=True)`.  The existing source target
releases set `training_eligible` to false and retain explicit readiness blockers.
The loader therefore correctly refuses them for function-level training.
Altering this gate without an admitted release would only hide the missing input
evidence.

There is not yet an executable function-level SmartBERT loader.  The existing
static-feature pipeline (`src/ml/features.py`) and local-LLM baseline
(`scripts/run_local_llm_baseline.py`) are contract-level consumers, not
function-release consumers.  Consequently, even an admissible function release
would still need code-only projections for those stages; this run neither
pretends those loaders exist nor routes around the current gates.

There is no legitimate family-disjoint split to freeze:

- no admitted label exists for `unchecked_external_call`;
- current CoinFabrik observations have no negatives and no verified clone-family
  closure;
- the synthetic candidate has neither a local license-qualified release nor a
  completed reserved-family screen; and
- EVuLLM's binary target cannot be converted into the three planned categories.

## Exact minimum input to unblock a release

One candidate source must provide, for each target that it is asked to
supervise: a local pinned release with applicable code-and-label reuse rights,
function code and exact label-to-function binding, a declared label scope,
project/clone family assignments, and a reserved-family exclusion result.
At least one category-compatible source is still needed for unchecked external
calls, and a non-access-control source or explicitly justified crosswalk is
needed for authorization.

Until those inputs exist, the scientifically correct state is: **training cannot
start; final evaluation is also not ready.**  No model, tokenizer, LLM, live
target, exploit, download, or push was run in this gate.
