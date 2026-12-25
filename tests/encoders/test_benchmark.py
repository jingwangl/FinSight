"""Benchmark controls that do not require reports, annotations or a GPU."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from benchmark_stats import components, paired
from build_colqwen2 import corpus, digest, write_json
from prepare_pages import ensure_manifest
from score_cache import atomic_arrays, load_arrays, valid_part


class BenchmarkTests(unittest.TestCase):
    def test_shared_issuer_connects_groups_transitively(self):
        labels = [
            {"A_10K_2022_3.jpg", "B_10K_2022_2.jpg"},
            {"C_10K_2023_4.jpg"},
            {"B_10K_2024_6.jpg", "C_10K_2024_8.jpg"},
            {"D_10K_2023_8.jpg"},
        ]
        self.assertEqual(components(labels).tolist(), ["A", "A", "A", "D"])

    def test_paired_comparison_uses_groups_and_question_means(self):
        result = paired([1, -0.5, 1], np.array(["A", "A", "B"]), {"seed": 42, "replicates": 1000})
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["delta_pp"], 50.0)
        self.assertEqual(result["ci95_pp"], [25.0, 100.0])
        self.assertEqual(result["sign_flip_p"], 0.5)

    def test_cache_checks_source_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch.npz"
            atomic_arrays(path, {"ids": np.arange(5)})
            write_json(path.with_suffix(".json"), {"signature": "a", "sha256": digest(path)})
            self.assertTrue(valid_part(path, "a"))
            np.testing.assert_array_equal(load_arrays(path)["ids"], np.arange(5))
            self.assertFalse(valid_part(path, "b"))
            path.write_bytes(b"broken")
            self.assertFalse(valid_part(path, "a"))

    def test_incomplete_or_changed_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                corpus(raw)
            path = raw / "manifest.jsonl"
            path.write_bytes(b"unrecognized")
            with self.assertRaises(ValueError):
                ensure_manifest(raw)
            self.assertEqual(path.read_bytes(), b"unrecognized")


if __name__ == "__main__":
    unittest.main()
