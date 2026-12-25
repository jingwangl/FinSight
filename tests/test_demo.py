"""End-to-end checks of the public NumPy-only example."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from correlation_retrieval import CONFIG, mix
from demo import SAMPLE, candidate_mask, replay


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = json.loads(SAMPLE.read_bytes())
        cls.cfg = json.loads(CONFIG.read_bytes())

    def test_nr42_uses_global_statistics_and_reproduces_page_ranks(self):
        output = replay(self.sample, self.cfg)
        self.assertEqual(self.sample["corpus_pages"], 96549)
        self.assertAlmostEqual(output["rho"], 0.5170189808)
        self.assertAlmostEqual(output["strength"], 0.6761734269)
        actual = {hit["page"]: hit["rank"] for hit in output["top"]}
        self.assertEqual(len(actual), 10)
        self.assertEqual(actual["TSLA_10K_2020_55.jpg"], 4)
        self.assertEqual(actual["TSLA_10K_2021_51.jpg"], 2)
        self.assertEqual(actual["TSLA_10K_2022_49.jpg"], 1)
        self.assertEqual(actual["TSLA_10K_2023_51.jpg"], 7)
        self.assertNotIn("evidence_pages", self.sample)
        self.assertNotIn("answer", self.sample)

    def test_uncorrected_head_and_invalid_strength(self):
        output = replay(self.sample, self.cfg, strength=0.0)
        self.assertEqual(output["top"][0]["page"], "AVGO_10K_2023_45.jpg")
        for strength in (-0.01, 1.51, float("nan")):
            with self.assertRaises(ValueError):
                replay(self.sample, self.cfg, strength)

    def test_pruning_retains_intermediate_winners_and_ties(self):
        raw = np.r_[np.full(15, 10.0), np.zeros(15), np.full(4, 6.0)]
        centered = np.r_[np.zeros(15), np.full(15, 10.0), np.full(4, 6.0)]
        mask = candidate_mask(raw, centered, 10, 1.5)
        self.assertTrue(mask[-4:].all())
        rng = np.random.default_rng(42)
        raw, centered = rng.normal(size=(2, 1000))
        mask = candidate_mask(raw, centered, 10, 1.5)
        self.assertLess(mask.sum(), len(mask))
        for value in np.linspace(0, 1.5, 151):
            scores = mix(raw, centered, value)
            full = np.argsort(-scores, kind="stable")[:10]
            compact = np.flatnonzero(mask)[np.argsort(-scores[mask], kind="stable")[:10]]
            np.testing.assert_array_equal(full, compact)


if __name__ == "__main__":
    unittest.main()
