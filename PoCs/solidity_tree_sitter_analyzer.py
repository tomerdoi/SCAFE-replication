"""Compiler-free structural analysis of Solidity source with Tree-sitter.

Install compatible parser wheels in the project's environment:
    pip install 'tree-sitter~=0.27.0' 'tree-sitter-solidity==1.2.13'

This module parses source only: it does not invoke solc or execute Solidity.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from tree_sitter import Language, Node, Parser
import tree_sitter_solidity


@dataclass(frozen=True)
class FunctionInfo:
    """A declared Solidity function and its source location."""

    contract: str | None
    name: str
    signature: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class CallEdge:
    """An approximate syntactic function-call edge."""

    caller: str
    callee: str
    kind: str  # "internal" or "external"
    line: int


@dataclass(frozen=True)
class CfgNode:
    """A source-level CFG node, usually corresponding to one statement."""

    id: str
    kind: str
    label: str
    start_line: int | None = None


@dataclass(frozen=True)
class CfgEdge:
    """A directed CFG edge, optionally annotated with a branch condition."""

    source: str
    target: str
    label: str = ""


class SoliditySourceAnalyzer:
    """Parse Solidity source without compilation and expose useful structure.

    Call edges are intentionally syntactic approximations. Correct resolution of
    inheritance, virtual dispatch, modifiers, and imported interfaces needs a
    semantic project-level analyzer.
    """

    _CONTRACT_TYPES = {
        "contract_declaration",
        "interface_declaration",
        "library_declaration",
    }
    _FUNCTION_TYPES = {
        "function_definition",
        "constructor_definition",
        "fallback_receive_definition",
    }

    def __init__(self, source: str) -> None:
        self.source = source
        self.source_bytes = source.encode("utf-8")
        # tree-sitter-solidity 1.2.13 exposes a legacy integer language handle.
        # The warning is from that upstream compatibility layer, not the source
        # being analysed; scope its suppression to this single conversion.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="int argument support is deprecated",
                category=DeprecationWarning,
            )
            language = Language(tree_sitter_solidity.language())
        self.tree = Parser(language).parse(self.source_bytes)
        self.root = self.tree.root_node

    @classmethod
    def from_file(cls, path: str | Path) -> "SoliditySourceAnalyzer":
        """Load UTF-8 Solidity source from an explicitly chosen local file."""
        return cls(Path(path).read_text(encoding="utf-8"))

    def parse_errors(self) -> list[dict[str, object]]:
        """Return locations where Tree-sitter recovered from malformed source."""
        return [
            {
                "text": self._text(node),
                "start_line": node.start_point.row + 1,
                "start_column": node.start_point.column + 1,
            }
            for node in self._walk(self.root)
            if node.type == "ERROR" or node.is_missing
        ]

    def contracts(self) -> list[str]:
        """Return contract, interface, and library declaration names."""
        return [
            self._text(node.child_by_field_name("name"))
            for node in self._walk(self.root)
            if node.type in self._CONTRACT_TYPES
        ]

    def functions(self) -> list[FunctionInfo]:
        """Return declared functions, constructors, fallbacks, and receivers."""
        results: list[FunctionInfo] = []

        for node in self._function_nodes():
            body = node.child_by_field_name("body")
            header_end = body.start_byte if body is not None else node.end_byte
            signature = self.source_bytes[node.start_byte:header_end].decode("utf-8").strip()
            results.append(
                FunctionInfo(
                    contract=self._enclosing_contract_name(node),
                    name=self._function_name(node),
                    signature=signature,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                )
            )

        return results

    def call_graph(self) -> list[CallEdge]:
        """Return approximate internal and external function-call edges."""
        known_functions: dict[str | None, set[str]] = {}
        for function in self.functions():
            known_functions.setdefault(function.contract, set()).add(function.name)

        edges: list[CallEdge] = []
        for function_node in self._function_nodes():
            contract = self._enclosing_contract_name(function_node)
            caller = f"{contract or '<source>'}.{self._function_name(function_node)}"

            for node in self._walk(function_node):
                if node.type != "call_expression":
                    continue

                function_part = node.child_by_field_name("function")
                if function_part is None:
                    continue

                callee_text = self._text(function_part)
                short_name = callee_text.rsplit(".", maxsplit=1)[-1]
                local_names = known_functions.get(contract, set())
                is_local = (
                    callee_text == short_name or callee_text.startswith("this.")
                ) and short_name in local_names

                edges.append(
                    CallEdge(
                        caller=caller,
                        callee=(f"{contract or '<source>'}.{short_name}" if is_local else callee_text),
                        kind="internal" if is_local else "external",
                        line=node.start_point.row + 1,
                    )
                )

        return edges

    def function_details(self) -> list[dict[str, object]]:
        """Return statement-level structural data for every function.

        Values are source spans and syntax nodes, not inferred runtime behaviour.
        This keeps the result reliable without invoking a compiler.
        """
        details: list[dict[str, object]] = []
        statement_types = {
            "variable_declaration_statement",
            "assignment_expression",
            "augmented_assignment_expression",
            "if_statement",
            "for_statement",
            "while_statement",
            "do_while_statement",
            "try_statement",
            "return_statement",
            "emit_statement",
            "revert_statement",
        }

        for function in self._function_nodes():
            body = function.child_by_field_name("body")
            parameters = [
                self._parameter_record(node)
                for node in self._walk(function)
                if node.type in {"parameter", "return_parameter"}
            ]
            # Function-body variable declarations are intentionally separate
            # from parameters and returns.
            local_variables = [
                self._variable_record(node)
                for node in self._walk(body)
                if node.type == "variable_declaration"
            ] if body else []

            details.append(
                {
                    "contract": self._enclosing_contract_name(function),
                    "name": self._function_name(function),
                    "source": self._node_record(function),
                    "parameters": [item for item in parameters if item["kind"] == "parameter"],
                    "returns": [item for item in parameters if item["kind"] == "return_parameter"],
                    "visibility": self._child_texts(function, "visibility"),
                    "mutability": self._child_texts(function, "state_mutability"),
                    "modifiers": [
                        self._node_record(node)
                        for node in function.children
                        if node.type == "modifier_invocation"
                    ],
                    "local_variables": local_variables,
                    "statements": [
                        self._node_record(node)
                        for node in self._walk(body)
                        if node.type in statement_types
                    ] if body else [],
                    "calls": [
                        self._call_record(node)
                        for node in self._walk(body)
                        if node.type == "call_expression"
                    ] if body else [],
                }
            )
        return details

    def contract_details(self) -> list[dict[str, object]]:
        """Return state variables and events grouped by their declaring contract."""
        details: list[dict[str, object]] = []
        for contract in self._walk(self.root):
            if contract.type not in self._CONTRACT_TYPES:
                continue
            details.append(
                {
                    "kind": contract.type.removesuffix("_declaration"),
                    "name": self._text(contract.child_by_field_name("name")),
                    "state_variables": [
                        self._variable_record(node)
                        for node in self._walk(contract)
                        if node.type == "state_variable_declaration"
                    ],
                    "events": [
                        self._node_record(node)
                        for node in self._walk(contract)
                        if node.type == "event_definition"
                    ],
                }
            )
        return details

    def cst_sexpr(self) -> str:
        """Return Tree-sitter's complete parenthesized CST for inspection."""
        return str(self.root)

    def control_flow_graph(
        self, function_name: str, contract_name: str | None = None
    ) -> dict[str, object]:
        """Build a compiler-free, statement-level CFG for one function.

        This is a structural CFG: branches, loops, return/revert, break, and
        continue are represented. Modifier expansion, inline assembly, and
        compiler-resolved dispatch are intentionally outside its scope.
        """
        matches = [
            node
            for node in self._function_nodes()
            if self._function_name(node) == function_name
            and (contract_name is None or self._enclosing_contract_name(node) == contract_name)
        ]
        if not matches:
            raise ValueError(f"Function not found: {contract_name or '*'}.{function_name}")
        if len(matches) > 1:
            raise ValueError("Function name is ambiguous; pass contract_name as well.")

        nodes: list[CfgNode] = []
        edges: list[CfgEdge] = []

        def add_node(kind: str, label: str, source: Node | None = None) -> str:
            node_id = f"n{len(nodes)}"
            nodes.append(
                CfgNode(
                    id=node_id,
                    kind=kind,
                    label=self._cfg_label(label),
                    start_line=(source.start_point.row + 1 if source is not None else None),
                )
            )
            return node_id

        def link(sources: list[str], target: str, label: str = "") -> None:
            edges.extend(CfgEdge(source, target, label) for source in sources)

        entry = add_node("entry", "ENTRY")
        exit_node = add_node("exit", "EXIT")

        def build_sequence(
            statements: list[Node], incoming: list[str], loop: tuple[str, str] | None = None
        ) -> list[str]:
            open_nodes = incoming
            for statement in statements:
                open_nodes = build_statement(statement, open_nodes, loop)
            return open_nodes

        def build_statement(
            statement: Node, incoming: list[str], loop: tuple[str, str] | None
        ) -> list[str]:
            if statement.type == "block_statement":
                return build_sequence(self._direct_statements(statement), incoming, loop)

            if statement.type == "if_statement":
                condition = add_node("condition", self._condition_label(statement), statement)
                link(incoming, condition)
                branches = self._direct_statements(statement)
                then_branch = branches[0] if branches else None
                else_branch = branches[1] if len(branches) > 1 else None
                then_entry = add_node("branch", "true branch", statement)
                edges.append(CfgEdge(condition, then_entry, "true"))
                then_out = build_statement(then_branch, [then_entry], loop) if then_branch else [then_entry]
                if else_branch:
                    else_entry = add_node("branch", "false branch", statement)
                    edges.append(CfgEdge(condition, else_entry, "false"))
                    else_out = build_statement(else_branch, [else_entry], loop)
                else:
                    else_out = [condition]
                return then_out + else_out

            if statement.type in {"for_statement", "while_statement", "do_while_statement"}:
                condition = add_node("loop_condition", self._condition_label(statement), statement)
                loop_exit = add_node("loop_exit", "loop exit", statement)
                link(incoming, condition)
                edges.append(CfgEdge(condition, loop_exit, "false"))
                body_candidates = self._direct_statements(statement)
                body = body_candidates[-1] if body_candidates else None
                if body is not None:
                    body_entry = add_node("loop_body", "loop body", statement)
                    edges.append(CfgEdge(condition, body_entry, "true"))
                    body_out = build_statement(body, [body_entry], (loop_exit, condition))
                    link(body_out, condition, "loop")
                else:
                    edges.append(CfgEdge(condition, condition, "true / loop"))
                return [loop_exit]

            if statement.type == "break_statement":
                block = add_node("break", self._text(statement), statement)
                link(incoming, block)
                edges.append(CfgEdge(block, loop[0] if loop else exit_node, "break"))
                return []

            if statement.type == "continue_statement":
                block = add_node("continue", self._text(statement), statement)
                link(incoming, block)
                edges.append(CfgEdge(block, loop[1] if loop else exit_node, "continue"))
                return []

            if statement.type in {"return_statement", "revert_statement"}:
                block = add_node(statement.type, self._text(statement), statement)
                link(incoming, block)
                edges.append(CfgEdge(block, exit_node, statement.type.removesuffix("_statement")))
                return []

            block = add_node(statement.type, self._text(statement), statement)
            link(incoming, block)
            return [block]

        function = matches[0]
        body = function.child_by_field_name("body")
        tails = build_sequence(self._direct_statements(body), [entry]) if body else [entry]
        link(tails, exit_node)
        return {
            "function": f"{self._enclosing_contract_name(function) or '<source>'}.{function_name}",
            "nodes": [asdict(node) for node in nodes],
            "edges": [asdict(edge) for edge in edges],
        }

    def cfg_dot(self, function_name: str, contract_name: str | None = None) -> str:
        """Export one structural CFG as Graphviz DOT."""
        graph = self.control_flow_graph(function_name, contract_name)
        lines = ["digraph solidity_cfg {", "  rankdir=TB;", "  node [fontname=Helvetica];"]
        for node in graph["nodes"]:
            shape = "oval" if node["kind"] in {"entry", "exit"} else "box"
            label = self._dot_escape(node["label"])
            lines.append(f'  {node["id"]} [shape={shape}, label="{label}"];')
        for edge in graph["edges"]:
            suffix = f' [label="{self._dot_escape(edge["label"])}"]' if edge["label"] else ""
            lines.append(f'  {edge["source"]} -> {edge["target"]}{suffix};')
        lines.append("}")
        return "\n".join(lines)

    def cst_dot(self, max_nodes: int = 500) -> str:
        """Export the Tree-sitter CST as Graphviz DOT without a Graphviz dependency."""
        lines = ["digraph solidity_cst {", "  node [shape=box, fontname=Helvetica];"]
        node_ids: dict[int, str] = {}

        for index, node in enumerate(self._walk(self.root)):
            if index >= max_nodes:
                break
            node_id = f"n{index}"
            node_ids[node.id] = node_id
            label = self._dot_escape(f"{node.type}\\nL{node.start_point.row + 1}")
            lines.append(f'  {node_id} [label="{label}"];')
            if node.parent is not None and node.parent.id in node_ids:
                lines.append(f"  {node_ids[node.parent.id]} -> {node_id};")

        lines.append("}")
        return "\n".join(lines)

    def summary(self) -> dict[str, object]:
        """Return JSON-serializable parse, declaration, and call information."""
        return {
            "has_parse_errors": self.root.has_error,
            "parse_errors": self.parse_errors(),
            "contracts": self.contracts(),
            "contract_details": self.contract_details(),
            "functions": [asdict(item) for item in self.functions()],
            "function_details": self.function_details(),
            "call_edges": [asdict(edge) for edge in self.call_graph()],
        }

    def _function_nodes(self) -> Iterator[Node]:
        yield from (node for node in self._walk(self.root) if node.type in self._FUNCTION_TYPES)

    def _function_name(self, node: Node) -> str:
        if node.type == "constructor_definition":
            return "constructor"
        name = node.child_by_field_name("name")
        return self._text(name) if name is not None else node.type.replace("_definition", "")

    def _enclosing_contract_name(self, node: Node) -> str | None:
        current = node.parent
        while current is not None:
            if current.type in self._CONTRACT_TYPES:
                return self._text(current.child_by_field_name("name"))
            current = current.parent
        return None

    def _text(self, node: Node | None) -> str:
        if node is None:
            return ""
        return self.source_bytes[node.start_byte:node.end_byte].decode("utf-8")

    def _node_record(self, node: Node) -> dict[str, object]:
        return {
            "kind": node.type,
            "text": self._text(node),
            "start_line": node.start_point.row + 1,
            "end_line": node.end_point.row + 1,
        }

    def _parameter_record(self, node: Node) -> dict[str, object]:
        return {
            "kind": node.type,
            "type": self._text(node.child_by_field_name("type")),
            "name": self._text(node.child_by_field_name("name")),
            "location": self._text(node.child_by_field_name("location")),
            "start_line": node.start_point.row + 1,
        }

    def _variable_record(self, node: Node) -> dict[str, object]:
        declaration = node
        if node.type == "state_variable_declaration":
            variable = node.child_by_field_name("name")
            value = node.child_by_field_name("value")
            type_node = node.child_by_field_name("type")
            return {
                "name": self._text(variable),
                "type": self._text(type_node),
                "initializer": self._text(value),
                "declaration": self._node_record(node),
            }
        return {
            "name": self._text(declaration.child_by_field_name("name")),
            "type": self._text(declaration.child_by_field_name("type")),
            "location": self._text(declaration.child_by_field_name("location")),
            "declaration": self._node_record(declaration),
        }

    def _call_record(self, node: Node) -> dict[str, object]:
        function = node.child_by_field_name("function")
        return {
            "callee": self._text(function),
            "arguments": [
                self._node_record(argument)
                for argument in node.children
                if argument.type == "call_argument"
            ],
            "source": self._node_record(node),
        }

    def _child_texts(self, node: Node, node_type: str) -> list[str]:
        return [self._text(child) for child in node.children if child.type == node_type]

    def _direct_statements(self, node: Node | None) -> list[Node]:
        if node is None:
            return []
        statement_types = {
            "block_statement", "expression_statement", "variable_declaration_statement",
            "if_statement", "for_statement", "while_statement", "do_while_statement",
            "continue_statement", "break_statement", "try_statement", "return_statement",
            "emit_statement", "assembly_statement", "revert_statement",
        }
        return [child for child in node.named_children if child.type in statement_types]

    def _condition_label(self, node: Node) -> str:
        condition = node.child_by_field_name("condition")
        if condition is not None:
            return f"{node.type.removesuffix('_statement')}: {self._text(condition)}"
        return self._text(node).split("{", maxsplit=1)[0].strip()

    @staticmethod
    def _cfg_label(value: str, limit: int = 120) -> str:
        single_line = " ".join(value.split())
        return single_line if len(single_line) <= limit else f"{single_line[:limit - 1]}…"

    @staticmethod
    def _walk(node: Node) -> Iterator[Node]:
        yield node
        for child in node.children:
            yield from SoliditySourceAnalyzer._walk(child)

    @staticmethod
    def _dot_escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')


EXAMPLE_CONTRACT = """
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface IERC20 {
    function transfer(address to, uint256 amount) external returns (bool);
}

contract Treasury {
    IERC20 private token;
    address public owner;

    constructor(IERC20 token_) {
        token = token_;
        owner = msg.sender;
    }

    function withdraw(address to, uint256 amount) external {
        _onlyOwner();
        _send(to, amount);
    }

    function _onlyOwner() internal view {
        require(msg.sender == owner, "not owner");
    }

    function _send(address to, uint256 amount) internal {
        bool ok = token.transfer(to, amount);
        require(ok, "transfer failed");
    }
}
"""


if __name__ == "__main__":
    analyzer = SoliditySourceAnalyzer(EXAMPLE_CONTRACT)
    print(json.dumps(analyzer.summary(), indent=2))

    output = Path("treasury_cst.dot")
    output.write_text(analyzer.cst_dot(), encoding="utf-8")
    print(f"Wrote {output.resolve()}")

    cfg_output = Path("treasury_withdraw_cfg.dot")
    cfg_output.write_text(analyzer.cfg_dot("withdraw", "Treasury"), encoding="utf-8")
    print(f"Wrote {cfg_output.resolve()}")
