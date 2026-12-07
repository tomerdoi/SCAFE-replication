import unittest

from src.ml.tree_sitter_structural import (
    MAX_BYTES,
    PREDICTIVE_FIELDS,
    observe_tree_sitter_structure,
)


class TreeSitterStructuralTest(unittest.TestCase):
    def test_known_contract_counts_and_relations(self):
        source = """
        contract C {
            uint value;
            function f(address target) external payable {
                require(target != address(0));
                if (value == 0) { target.call(""); }
                value = 1;
            }
        }
        """
        result = observe_tree_sitter_structure(source)
        values = result["values"]
        self.assertEqual(tuple(values), PREDICTIVE_FIELDS)
        self.assertEqual(values["ts_contracts"], 1)
        self.assertEqual(values["ts_functions"], 1)
        self.assertEqual(values["ts_state_variables"], 1)
        self.assertEqual(values["ts_payable_functions"], 1)
        self.assertEqual(values["ts_if_statements"], 1)
        self.assertGreaterEqual(values["ts_member_calls"], 1)
        self.assertEqual(values["ts_external_call_before_state_write_functions"], 1)
        self.assertEqual(values["ts_guard_before_external_call_functions"], 1)
        self.assertEqual(result["provenance"]["status"], "clean")

    def test_loop_cfg_proxy_and_recovery_diagnostics(self):
        clean = observe_tree_sitter_structure(
            "contract C { function f() external { while (true) { break; } } }"
        )
        self.assertEqual(clean["values"]["ts_loops"], 1)
        self.assertEqual(clean["values"]["ts_cfg_cyclomatic_max"], 2)
        broken = observe_tree_sitter_structure("contract C { function f(")
        self.assertTrue(broken["provenance"]["has_error"])
        self.assertFalse(broken["provenance"]["diagnostics_are_predictors"])

    def test_input_bound(self):
        with self.assertRaises(ValueError):
            observe_tree_sitter_structure(None)
        with self.assertRaises(ValueError):
            observe_tree_sitter_structure("x" * (MAX_BYTES + 1))


if __name__ == "__main__":
    unittest.main()
