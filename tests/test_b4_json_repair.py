from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from b4_local_agent_llm import _extract_first_json_object, _parse_execution_plan


class JsonRepairTests(unittest.TestCase):
    def test_repairs_missing_outer_brace_in_direct_plan(self) -> None:
        plan = _parse_execution_plan('{"use_plan":false,"steps":[]\n')

        self.assertEqual(plan, {"use_plan": False, "steps": []})

    def test_repairs_multiple_missing_container_closers(self) -> None:
        value = _extract_first_json_object(
            '{"outer":[{"value":1',
            kind="test",
        )

        self.assertEqual(value, {"outer": [{"value": 1}]})

    def test_does_not_guess_an_unterminated_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "contains no valid JSON object"):
            _extract_first_json_object('{"value":"unfinished', kind="test")


if __name__ == "__main__":
    unittest.main()
