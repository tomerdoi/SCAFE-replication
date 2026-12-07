"""Bounded, compiler-free Solidity structure and CFG-proxy observations.

The predictive fields in this module are fixed from grammar constructs. Parser
status and recovery diagnostics are returned separately and must not be used as
model inputs because they can encode corpus/toolchain provenance.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
import warnings

from tree_sitter import Language, Node, Parser
import tree_sitter_solidity


VERSION = "tree-sitter-structural-v1"
MAX_BYTES = 2 * 1024**2

PREDICTIVE_FIELDS = (
    "ts_contracts",
    "ts_interfaces",
    "ts_libraries",
    "ts_inheritance_edges",
    "ts_functions",
    "ts_constructors",
    "ts_modifiers",
    "ts_state_variables",
    "ts_events",
    "ts_custom_errors",
    "ts_parameters",
    "ts_payable_functions",
    "ts_view_pure_functions",
    "ts_calls",
    "ts_member_calls",
    "ts_low_level_calls",
    "ts_delegatecalls",
    "ts_require_assert_calls",
    "ts_if_statements",
    "ts_loops",
    "ts_try_statements",
    "ts_catch_clauses",
    "ts_returns",
    "ts_reverts",
    "ts_emits",
    "ts_assignments",
    "ts_assembly_blocks",
    "ts_unchecked_blocks",
    "ts_cfg_nodes",
    "ts_cfg_edges",
    "ts_cfg_components",
    "ts_cfg_cyclomatic_total",
    "ts_cfg_cyclomatic_max",
    "ts_cfg_cyclomatic_mean",
    "ts_max_branch_nesting",
    "ts_max_function_statements",
    "ts_mean_function_statements",
    "ts_external_call_before_state_write_functions",
    "ts_guard_before_external_call_functions",
    "ts_external_call_in_loop_functions",
)

_FUNCTION_TYPES = {
    "function_definition",
    "constructor_definition",
    "fallback_receive_definition",
}
_LOOP_TYPES = {"for_statement", "while_statement", "do_while_statement"}
_DECISION_TYPES = {"if_statement", "for_statement", "while_statement", "do_while_statement", "catch_clause"}
_STATEMENT_TYPES = {
    "expression_statement",
    "variable_declaration_statement",
    "if_statement",
    "for_statement",
    "while_statement",
    "do_while_statement",
    "continue_statement",
    "break_statement",
    "try_statement",
    "return_statement",
    "emit_statement",
    "assembly_statement",
    "revert_statement",
}
_LOW_LEVEL_NAMES = {"call", "callcode", "delegatecall", "staticcall", "send", "transfer"}
_GUARD_NAMES = {"require", "assert"}


def _language() -> Language:
    # The current Solidity wheel exposes a legacy integer handle. Limit the
    # compatibility warning to this conversion; do not suppress other warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="int argument support is deprecated",
            category=DeprecationWarning,
        )
        return Language(tree_sitter_solidity.language())


def _walk(root: Node):
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        yield node, depth
        stack.extend((child, depth + 1) for child in reversed(node.children))


def _text(source: bytes, node: Node | None) -> str:
    if node is None:
        return ""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _callee(source: bytes, call: Node) -> tuple[str, str]:
    function = call.child_by_field_name("function")
    value = _text(source, function)
    return value, value.rsplit(".", 1)[-1]


def _inside(node: Node, ancestor_types: set[str], stop: Node) -> bool:
    current = node.parent
    while current is not None and current != stop:
        if current.type in ancestor_types:
            return True
        current = current.parent
    return False


def _branch_depth(node: Node, function: Node) -> int:
    depth = 0
    current = node.parent
    while current is not None and current != function:
        if current.type in _DECISION_TYPES:
            depth += 1
        current = current.parent
    return depth


def observe_tree_sitter_structure(source: str) -> dict[str, object]:
    """Return fixed numeric structure fields plus non-predictive diagnostics.

    Solidity is parsed but never compiled or executed. Input size is bounded to
    keep batch workers predictable. Recovery diagnostics are preserved as audit
    metadata while partial structural counts remain available for sensitivity
    analyses.
    """
    if not isinstance(source, str):
        raise ValueError("Expected Solidity source as str")
    source_bytes = source.encode("utf-8")
    if len(source_bytes) > MAX_BYTES:
        raise ValueError(f"Source exceeds {MAX_BYTES} bytes")

    parser = Parser(_language())
    tree = parser.parse(source_bytes)
    root = tree.root_node
    walked = list(_walk(root))
    nodes = [node for node, _ in walked]
    counts = Counter(node.type for node in nodes)
    max_depth = max((depth for _, depth in walked), default=0)
    errors = sum(node.type == "ERROR" for node in nodes)
    missing = sum(bool(node.is_missing) for node in nodes)

    state_names = {
        _text(source_bytes, node.child_by_field_name("name"))
        for node in nodes
        if node.type == "state_variable_declaration"
    }
    state_names.discard("")
    functions = [node for node in nodes if node.type in _FUNCTION_TYPES]
    function_statement_counts: list[int] = []
    cyclomatic: list[int] = []
    cfg_nodes = 0
    cfg_edges = 0
    call_before_write = 0
    guard_before_call = 0
    call_in_loop = 0
    max_branch_nesting = 0

    for function in functions:
        descendants = [node for node, _ in _walk(function)]
        statements = [node for node in descendants if node.type in _STATEMENT_TYPES]
        decisions = [node for node in descendants if node.type in _DECISION_TYPES]
        function_statement_counts.append(len(statements))
        complexity = 1 + len(decisions)
        cyclomatic.append(complexity)
        # Statement-level CFG proxy: entry + exit + statements, with one extra
        # edge per decision. Terminal statements may reduce reachable edges, so
        # these are declared structural proxies rather than compiler CFG counts.
        local_nodes = len(statements) + 2
        cfg_nodes += local_nodes
        cfg_edges += max(1, local_nodes - 1 + len(decisions))
        max_branch_nesting = max(
            max_branch_nesting,
            max((_branch_depth(node, function) for node in statements), default=0),
        )

        calls: list[tuple[Node, str, str]] = []
        guards: list[Node] = []
        for node in descendants:
            if node.type != "call_expression":
                continue
            callee, short = _callee(source_bytes, node)
            calls.append((node, callee, short))
            if short in _GUARD_NAMES:
                guards.append(node)
        external = [item for item in calls if "." in item[1]]

        writes: list[Node] = []
        for node in descendants:
            if node.type not in {"assignment_expression", "augmented_assignment_expression", "update_expression"}:
                continue
            left = node.child_by_field_name("left") or node.child_by_field_name("argument")
            left_text = _text(source_bytes, left)
            first_name = re.match(r"[A-Za-z_$][A-Za-z0-9_$]*", left_text)
            if first_name and first_name.group(0) in state_names:
                writes.append(node)

        if any(call.start_byte < write.start_byte for call, _, _ in external for write in writes):
            call_before_write += 1
        if any(guard.start_byte < call.start_byte for guard in guards for call, _, _ in external):
            guard_before_call += 1
        if any(_inside(call, _LOOP_TYPES, function) for call, _, _ in external):
            call_in_loop += 1

    all_calls = [node for node in nodes if node.type == "call_expression"]
    call_names = [_callee(source_bytes, node) for node in all_calls]
    member_calls = [(node, callee, short) for node, (callee, short) in zip(all_calls, call_names) if "." in callee]
    low_level = [item for item in member_calls if item[2] in _LOW_LEVEL_NAMES]
    guards = [item for item in call_names if item[1] in _GUARD_NAMES]
    mean_statements = (
        sum(function_statement_counts) / len(function_statement_counts)
        if function_statement_counts else 0.0
    )
    mean_cyclomatic = sum(cyclomatic) / len(cyclomatic) if cyclomatic else 0.0

    values = {
        "ts_contracts": counts["contract_declaration"],
        "ts_interfaces": counts["interface_declaration"],
        "ts_libraries": counts["library_declaration"],
        "ts_inheritance_edges": counts["inheritance_specifier"],
        "ts_functions": counts["function_definition"],
        "ts_constructors": counts["constructor_definition"],
        "ts_modifiers": counts["modifier_definition"],
        "ts_state_variables": counts["state_variable_declaration"],
        "ts_events": counts["event_definition"],
        "ts_custom_errors": counts["error_declaration"],
        "ts_parameters": counts["parameter"],
        "ts_payable_functions": sum("payable" in _text(source_bytes, node).split("{", 1)[0] for node in functions),
        "ts_view_pure_functions": sum(bool(re.search(r"\b(?:view|pure)\b", _text(source_bytes, node).split("{", 1)[0])) for node in functions),
        "ts_calls": len(all_calls),
        "ts_member_calls": len(member_calls),
        "ts_low_level_calls": len(low_level),
        "ts_delegatecalls": sum(item[2] == "delegatecall" for item in member_calls),
        "ts_require_assert_calls": len(guards),
        "ts_if_statements": counts["if_statement"],
        "ts_loops": sum(counts[name] for name in _LOOP_TYPES),
        "ts_try_statements": counts["try_statement"],
        "ts_catch_clauses": counts["catch_clause"],
        "ts_returns": counts["return_statement"],
        "ts_reverts": counts["revert_statement"],
        "ts_emits": counts["emit_statement"],
        "ts_assignments": counts["assignment_expression"] + counts["augmented_assignment_expression"] + counts["update_expression"],
        "ts_assembly_blocks": counts["assembly_statement"],
        "ts_unchecked_blocks": counts["unchecked"],
        "ts_cfg_nodes": cfg_nodes,
        "ts_cfg_edges": cfg_edges,
        "ts_cfg_components": len(functions),
        "ts_cfg_cyclomatic_total": sum(cyclomatic),
        "ts_cfg_cyclomatic_max": max(cyclomatic, default=0),
        "ts_cfg_cyclomatic_mean": mean_cyclomatic,
        "ts_max_branch_nesting": max_branch_nesting,
        "ts_max_function_statements": max(function_statement_counts, default=0),
        "ts_mean_function_statements": mean_statements,
        "ts_external_call_before_state_write_functions": call_before_write,
        "ts_guard_before_external_call_functions": guard_before_call,
        "ts_external_call_in_loop_functions": call_in_loop,
    }
    if tuple(values) != PREDICTIVE_FIELDS:
        raise AssertionError("Predictive field order drifted")
    return {
        "values": values,
        "observation_mask": dict.fromkeys(PREDICTIVE_FIELDS, bool(source.strip())),
        "provenance": {
            "version": VERSION,
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_bytes": len(source_bytes),
            "status": "clean" if not root.has_error else "recovered_with_errors",
            "has_error": bool(root.has_error),
            "error_nodes": errors,
            "missing_nodes": missing,
            "named_nodes": sum(bool(node.is_named) for node in nodes),
            "max_cst_depth": max_depth,
            "model_input_approved": False,
            "diagnostics_are_predictors": False,
        },
    }
