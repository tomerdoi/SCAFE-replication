# Integrated SCAFE function dataset

This CSV is an intake/integration release. `function_code` is the only model-input
field; `source_metadata_json` and `non_model_evidence_json` must never be fed to a model.

Synthetic AST-injection labels are limited to reentrancy and the narrower unchecked-send
subcategory. Access injections, CVE generic access-control labels, missing source claims,
and unmarked functions are not converted into authorization or negative labels.

No record is currently eligible for training/evaluation: reserved overlap, original
source-code rights, clone-family closure, target alignment, and grouped split gates remain.
