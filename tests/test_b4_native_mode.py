from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from b4_local_agent_llm import _build_prompt_messages, _parse_native_model_output


class NativeModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "read a file"},
        ]
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "file_reader",
                    "description": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]

    def test_native_messages_have_no_json_envelope_instruction(self) -> None:
        native_messages = _build_prompt_messages(
            self.messages,
            self.tools,
            include_tools_schema=False,
        )

        self.assertEqual(native_messages, self.messages)
        self.assertNotIn("IMPORTANT OUTPUT FORMAT", str(native_messages))
        self.assertNotIn("Available tools JSON schema", str(native_messages))

    def test_prompt_messages_keep_schema_and_json_instruction(self) -> None:
        prompt_messages = _build_prompt_messages(
            self.messages,
            self.tools,
            include_tools_schema=True,
        )

        rendered = str(prompt_messages)
        self.assertIn("IMPORTANT OUTPUT FORMAT", rendered)
        self.assertIn("Available tools JSON schema", rendered)

    def test_prompt_schema_keeps_full_b3_tool_definition(self) -> None:
        tools = [
            {
                **self.tools[0],
                "function": {
                    **self.tools[0]["function"],
                    "x-returns": {"type": "object", "properties": {"content": {"type": "string"}}},
                },
            }
        ]

        prompt_messages = _build_prompt_messages(
            self.messages,
            tools,
            include_tools_schema=True,
        )

        self.assertIn("x-returns", prompt_messages[0]["content"])

    def test_native_xml_tool_call_is_normalized(self) -> None:
        _, message = _parse_native_model_output(
            """
            <tool_call>
            <function=file_reader>
            <parameter=path>docs/agent_intro.txt</parameter>
            </function>
            </tool_call>
            """
        )

        self.assertEqual(message["content"], "")
        self.assertEqual(
            message["tool_calls"],
            [
                {
                    "id": "call_001",
                    "name": "file_reader",
                    "args": {"path": "docs/agent_intro.txt"},
                }
            ],
        )

    def test_native_plain_text_becomes_final_answer(self) -> None:
        _, message = _parse_native_model_output("这是最终回答。")

        self.assertEqual(message["content"], "这是最终回答。")
        self.assertEqual(message["tool_calls"], [])

    def test_malformed_native_xml_is_not_treated_as_final_text(self) -> None:
        with self.assertRaises(json.JSONDecodeError):
            _parse_native_model_output("<tool_call><function=file_reader>")


if __name__ == "__main__":
    unittest.main()
