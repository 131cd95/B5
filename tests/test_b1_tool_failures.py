from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import b1_agent_runtime
from b1_agent_runtime import (
    _append_plan_step_instruction,
    _replan_instruction,
    _skill_output,
    _tool_failures,
)


def tool_message(name: str, status: str, *, output=None, error=None) -> dict:
    result = {
        "skill_name": name,
        "status": status,
        "input": {},
        "output": output,
        "error": error,
        "latency_ms": 1.0,
    }
    return {
        "role": "tool",
        "tool_call_id": f"call_{name}",
        "name": name,
        "content": json.dumps(result),
        "status": status,
    }


class ToolFailureTests(unittest.TestCase):
    def test_future_skill_error_is_detected_without_name_registration(self) -> None:
        messages = [
            tool_message(
                "future_skill",
                "error",
                error={"type": "RuntimeError", "message": "boom"},
            )
        ]

        failures = _tool_failures(messages)

        self.assertEqual(failures[0]["tool"], "future_skill")
        self.assertEqual(failures[0]["reason"], "skill_error")
        self.assertIn("future_skill", _replan_instruction(failures))

    def test_all_failures_in_a_multi_tool_round_are_reported(self) -> None:
        messages = [
            tool_message("ok_skill", "success", output={"value": 1}),
            tool_message("bad_skill", "error", error={"message": "bad input"}),
            {"name": "broken_protocol", "content": "not-json", "status": "success"},
        ]

        failures = _tool_failures(messages)

        self.assertEqual([item["tool"] for item in failures], ["bad_skill", "broken_protocol"])

    def test_empty_local_search_remains_an_unusable_result(self) -> None:
        failures = _tool_failures(
            [tool_message("local_file_search", "success", output={"results": []})]
        )

        self.assertEqual(failures[0]["reason"], "empty_result")

    def test_shared_output_parser_replaces_skill_specific_helpers(self) -> None:
        output = _skill_output(
            [tool_message("speech_to_text", "success", output={"text": "hello"})],
            "speech_to_text",
            ("text",),
        )

        self.assertEqual(output, {"text": "hello"})

    def test_plan_step_instruction_is_transient_user_suffix(self) -> None:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
        ]

        call_messages = _append_plan_step_instruction(messages, "PLAN EXECUTION MODE")

        self.assertEqual(messages[-1]["content"], "task")
        self.assertEqual(call_messages[-1]["role"], "user")
        self.assertTrue(call_messages[-1]["content"].startswith("[PLAN_STEP_INSTRUCTION]"))
        self.assertNotIn("PLAN EXECUTION MODE", call_messages[0]["content"])

    def test_run_agent_replans_after_an_unknown_future_skill_fails(self) -> None:
        first_decision = {
            "status": "success",
            "execution_mode": "direct",
            "execution_plan": {"use_plan": False, "steps": []},
            "ai_message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_future", "name": "future_skill", "args": {}}
                ],
            },
        }
        recovery_decision = {
            "status": "success",
            "execution_mode": "direct",
            "execution_plan": {"use_plan": False, "steps": []},
            "ai_message": {
                "role": "assistant",
                "content": "recovered",
                "tool_calls": [],
            },
        }

        def execute_tool_calls(calls, *_args):
            return [
                tool_message(
                    calls[0]["name"],
                    "error",
                    error={"type": "RuntimeError", "message": "future failure"},
                )
            ]

        b3 = types.ModuleType("b3_tool_layer")
        b3.execute_tool_calls = execute_tool_calls
        b3.get_tools_schema = lambda *_args: []
        b5 = types.ModuleType("b5_memory")
        b5.load_memory = lambda *_args: {"status": "success", "selected_memory_docs": []}

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prompt = root / "prompt.txt"
            prompt.write_text("system", encoding="utf-8")
            runtime_input = root / "input.json"
            runtime_input.write_text(
                json.dumps(
                    {
                        "execution_mode": "integrated",
                        "input_type": "text",
                        "conversation_id": "replan-test",
                        "system_prompt_path": str(prompt),
                        "toolset": "test_tools",
                        "max_turns": 2,
                        "save_memory": "none",
                        "user_input": "run a future skill",
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.dict(sys.modules, {"b3_tool_layer": b3, "b5_memory": b5}),
                patch.object(
                    b1_agent_runtime,
                    "generate_agent_decision",
                    side_effect=[first_decision, recovery_decision],
                ),
            ):
                result = b1_agent_runtime.run_agent(
                    str(runtime_input),
                    str(root / "tools.yaml"),
                    str(root / "memory.yaml"),
                    str(root / "model.yaml"),
                    str(root / "output"),
                    "mock",
                )

            trace = json.loads((root / "output" / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual(result["final_answer"], "recovered")
            self.assertEqual(trace["planning_events"][1]["stage"], "replan_after_tool_failure")
            self.assertEqual(trace["planning_events"][1]["trigger_tools"], ["future_skill"])


if __name__ == "__main__":
    unittest.main()
