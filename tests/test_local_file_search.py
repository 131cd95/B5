from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skills.local_file_search import local_file_search


class LocalFileSearchTests(unittest.TestCase):
    def test_exact_phrase_still_ranks_first_with_hybrid_score(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            docs = data_root / "docs"
            docs.mkdir(parents=True, exist_ok=True)
            (docs / "exact.md").write_text(
                "Agent工具调用 is the central phrase. Agent工具调用 appears twice.",
                encoding="utf-8",
            )
            (docs / "separated.md").write_text(
                "Agent runtime records may include a later 工具调用 event.",
                encoding="utf-8",
            )

            results = local_file_search(
                "Agent 工具调用",
                data_root=str(data_root),
                root_dir="docs",
                top_k=2,
            )["results"]

            self.assertEqual(results[0]["path"], "docs/exact.md")
            self.assertTrue(results[0]["phrase_matched"])
            self.assertIn("semantic_score", results[0])
            self.assertIn("lexical_score", results[0])
            self.assertIn("semantic_matched", results[0])


if __name__ == "__main__":
    unittest.main()
