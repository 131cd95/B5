from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from b4_local_agent_llm import (
    KVCacheEntry,
    PLAN_STEP_INSTRUCTION_MARKER,
    _KV_CACHE,
    _KV_CPU_CACHE,
    _build_prompt_messages,
    _classify_kv_hit,
    _clear_kv_cache,
    _evict_kv_cache,
    _has_plan_step_instruction_suffix,
    _kv_namespace,
    _make_kv_cache_key,
    _token_ids_are_prefix,
    generate_ai_message,
)


class DummyTokenizer:
    chat_template = "{{ messages }}"


class KVCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        _clear_kv_cache()
        self.model_identity = ("model", "tokenizer", "true", "true", "bf16", "auto", "none")
        self.messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "hello"},
        ]
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "file_reader",
                    "description": "read",
                    "parameters": {"type": "object"},
                },
            }
        ]

    def test_token_prefix_hit_and_miss(self) -> None:
        self.assertTrue(_token_ids_are_prefix((1, 2, 3), (1, 2, 3, 4)))
        self.assertFalse(_token_ids_are_prefix((1, 2, 3), (1, 9, 3, 4)))

    def test_system_prompt_change_changes_key(self) -> None:
        first = _make_kv_cache_key(
            model_identity=self.model_identity,
            tokenizer=DummyTokenizer(),
            backend="transformers",
            namespace="ai_message.normal.prompt_schema",
            schema_injection="prompt",
            tools_schema=self.tools,
            prompt_messages=self.messages,
            template_kwargs={},
        )
        changed_messages = [
            {"role": "system", "content": "changed system"},
            {"role": "user", "content": "hello"},
        ]
        second = _make_kv_cache_key(
            model_identity=self.model_identity,
            tokenizer=DummyTokenizer(),
            backend="transformers",
            namespace="ai_message.normal.prompt_schema",
            schema_injection="prompt",
            tools_schema=self.tools,
            prompt_messages=changed_messages,
            template_kwargs={},
        )

        self.assertNotEqual(first, second)

    def test_tools_schema_change_changes_key(self) -> None:
        first = _make_kv_cache_key(
            model_identity=self.model_identity,
            tokenizer=DummyTokenizer(),
            backend="transformers",
            namespace="ai_message.normal.prompt_schema",
            schema_injection="prompt",
            tools_schema=self.tools,
            prompt_messages=self.messages,
            template_kwargs={},
        )
        changed_tools = [
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "calculate",
                    "parameters": {"type": "object"},
                },
            }
        ]
        second = _make_kv_cache_key(
            model_identity=self.model_identity,
            tokenizer=DummyTokenizer(),
            backend="transformers",
            namespace="ai_message.normal.prompt_schema",
            schema_injection="prompt",
            tools_schema=changed_tools,
            prompt_messages=self.messages,
            template_kwargs={},
        )

        self.assertNotEqual(first, second)

    def test_conversation_id_changes_key(self) -> None:
        first = _make_kv_cache_key(
            model_identity=self.model_identity,
            tokenizer=DummyTokenizer(),
            backend="transformers",
            namespace="ai_message.normal.prompt_schema",
            schema_injection="prompt",
            tools_schema=self.tools,
            prompt_messages=self.messages,
            template_kwargs={},
            conversation_id="conversation_a",
        )
        second = _make_kv_cache_key(
            model_identity=self.model_identity,
            tokenizer=DummyTokenizer(),
            backend="transformers",
            namespace="ai_message.normal.prompt_schema",
            schema_injection="prompt",
            tools_schema=self.tools,
            prompt_messages=self.messages,
            template_kwargs={},
            conversation_id="conversation_b",
        )

        self.assertNotEqual(first, second)

    def test_plan_and_normal_namespaces_do_not_overlap(self) -> None:
        self.assertEqual(_kv_namespace("plan_decision", "prompt"), "plan_decision")
        self.assertEqual(
            _kv_namespace("ai_message.normal", "prompt"),
            "ai_message.normal.prompt_schema",
        )
        self.assertEqual(
            _kv_namespace("ai_message.plan_step", "native"),
            "ai_message.plan_step.native_tools",
        )

    def test_hit_scope_distinguishes_internal_tool_loop_and_conversation(self) -> None:
        entry = KVCacheEntry(
            namespace="test",
            input_ids_prefix=(1,),
            attention_mask_prefix=(1,),
            past_key_values=None,
            token_count=1,
            created_at=time.time(),
            last_used_at=time.time(),
            source_roles=("system", "user"),
            source_message_count=2,
        )
        internal_messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_001", "name": "file_reader", "args": {}}]},
            {"role": "tool", "content": "{}", "tool_call_id": "call_001", "name": "file_reader", "status": "success"},
        ]
        conversation_messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "answer", "tool_calls": []},
            {"role": "user", "content": "turn 2"},
        ]

        self.assertEqual(_classify_kv_hit(entry, internal_messages), "turn_internal")
        self.assertEqual(_classify_kv_hit(entry, conversation_messages), "conversation")

    def test_plan_step_suffix_is_detected_without_touching_normal_messages(self) -> None:
        normal_messages = self.messages
        plan_messages = [
            *self.messages,
            {
                "role": "user",
                "content": f"{PLAN_STEP_INSTRUCTION_MARKER}\nPLAN EXECUTION MODE\nCurrent step: 1",
            },
        ]

        self.assertFalse(_has_plan_step_instruction_suffix(normal_messages))
        self.assertTrue(_has_plan_step_instruction_suffix(plan_messages))

    def test_plan_step_cacheable_base_excludes_transient_instruction(self) -> None:
        plan_messages = [
            *self.messages,
            {
                "role": "user",
                "content": f"{PLAN_STEP_INSTRUCTION_MARKER}\nPLAN EXECUTION MODE\nCurrent step: 1",
            },
        ]
        full_prompt = _build_prompt_messages(
            plan_messages,
            self.tools,
            include_tools_schema=True,
        )
        cacheable_base = _build_prompt_messages(
            plan_messages[:-1],
            self.tools,
            include_tools_schema=True,
        )

        self.assertIn(PLAN_STEP_INSTRUCTION_MARKER, str(full_prompt))
        self.assertNotIn(PLAN_STEP_INSTRUCTION_MARKER, str(cacheable_base))

    def test_prompt_keeps_latest_user_message_for_multi_turn_cache(self) -> None:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "turn one"},
            {"role": "assistant", "content": "answer one", "tool_calls": []},
            {"role": "user", "content": "turn two"},
        ]

        prompt = _build_prompt_messages(
            messages,
            self.tools,
            include_tools_schema=True,
        )
        cacheable_base = _build_prompt_messages(
            messages,
            self.tools,
            include_tools_schema=True,
        )

        self.assertEqual(prompt[-1], messages[-1])
        self.assertEqual(prompt[1]["content"], "turn one")
        self.assertEqual(prompt[3]["content"], "turn two")
        self.assertEqual(prompt, cacheable_base)

    def test_lru_and_ttl_eviction(self) -> None:
        now = time.time()
        _KV_CACHE[("old",)] = KVCacheEntry(
            namespace="test",
            input_ids_prefix=(1,),
            attention_mask_prefix=(1,),
            past_key_values=None,
            token_count=1,
            created_at=now - 10,
            last_used_at=now - 10,
        )
        _KV_CACHE[("new",)] = KVCacheEntry(
            namespace="test",
            input_ids_prefix=(1, 2),
            attention_mask_prefix=(1, 1),
            past_key_values=None,
            token_count=2,
            created_at=now,
            last_used_at=now,
        )

        _evict_kv_cache(
            now,
            {
                "ttl_seconds": 1,
                "max_entries": 8,
                "max_tokens_per_entry": 8192,
                "max_total_gpu_mb": 2048,
            },
        )

        self.assertNotIn(("old",), _KV_CACHE)
        self.assertIn(("new",), _KV_CACHE)
        self.assertNotIn(("old",), _KV_CPU_CACHE)

    def test_gpu_lru_eviction_offloads_to_cpu_cache(self) -> None:
        now = time.time()
        _KV_CACHE[("first",)] = KVCacheEntry(
            namespace="test",
            input_ids_prefix=(1,),
            attention_mask_prefix=(1,),
            past_key_values=None,
            token_count=1,
            created_at=now,
            last_used_at=now,
        )
        _KV_CACHE[("second",)] = KVCacheEntry(
            namespace="test",
            input_ids_prefix=(2,),
            attention_mask_prefix=(1,),
            past_key_values=None,
            token_count=1,
            created_at=now,
            last_used_at=now,
        )

        _evict_kv_cache(
            now,
            {
                "ttl_seconds": 300,
                "max_entries": 1,
                "max_tokens_per_entry": 8192,
                "max_total_gpu_mb": 2048,
                "cpu_enabled": True,
                "cpu_max_entries": 8,
                "cpu_max_total_mb": 8192,
            },
        )

        self.assertNotIn(("first",), _KV_CACHE)
        self.assertIn(("first",), _KV_CPU_CACHE)
        self.assertEqual(_KV_CPU_CACHE[("first",)].residency, "cpu")

    def test_mock_ai_message_protocol_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_config = root / "model.yaml"
            model_config.write_text("model:\n  backend: transformers\n", encoding="utf-8")
            result = generate_ai_message(
                str(model_config),
                self.messages,
                self.tools,
                mode="mock",
                artifact_dir=str(root),
                artifact_stem="mock",
            )

            self.assertEqual(result["status"], "success")
            self.assertEqual(set(result["ai_message"]), {"role", "content", "tool_calls"})
            self.assertIn(result["ai_message"]["role"], {"assistant"})
            raw = json.loads((root / "mock_raw_model_output.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["kv_cache"]["event"], "skipped")
            self.assertEqual(raw["kv_cache"]["reason"], "mock_mode")


if __name__ == "__main__":
    unittest.main()
