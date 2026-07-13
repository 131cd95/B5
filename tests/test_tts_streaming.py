from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from skills.text_to_speech import _split_text


class TtsStreamingTests(unittest.TestCase):
    def test_split_text_prefers_short_natural_chunks(self) -> None:
        text = (
            "你好，这是第一阶段流式语音测试。"
            "现在系统会按短句逐段合成，并在每一段完成后立刻返回音频。"
            "后续再接入模型文本流。"
            "这样用户不用等待整段回答全部合成完成，就可以先听到第一句内容。"
        )

        chunks = _split_text(text, max_chunk_chars=60, min_chunk_chars=20, hard_max_chunk_chars=80)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= 80 for chunk in chunks))
        self.assertIn("流式语音测试", chunks[0])


if __name__ == "__main__":
    unittest.main()
