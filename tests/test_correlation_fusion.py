"""Analytic and small-corpus checks for the full-query visual + text path."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from correlation_retrieval import CONFIG, calibration, explain, merge, ranked, retrieve

CFG = dict(json.loads(CONFIG.read_bytes()), depth=3, top_k=2)


class CorrelationTest(unittest.TestCase):
    def test_pearson_on_subtracted_part(self):
        raw = np.array([1.0, 2.0, 3.0, 4.0])
        bias = np.array([2.0, 1.0, 3.0, 2.0])
        rho, strength = calibration(raw, raw - bias, CFG)
        self.assertAlmostEqual(rho, 1 / np.sqrt(10))
        self.assertAlmostEqual(strength, 1.4 * (1 - rho))
        self.assertNotAlmostEqual(rho, np.corrcoef(raw, raw - bias)[0, 1])

    def test_cap_and_constant_signal(self):
        a = np.arange(1.0, 6.0)
        rho, strength = calibration(a, a * 2, CFG)
        self.assertAlmostEqual(rho, -1.0)
        self.assertEqual(strength, 1.5)
        self.assertEqual(calibration(a, a - 2, CFG), (0.0, 0.0))
        self.assertEqual(calibration(a * 0, a, CFG), (0.0, 0.0))
        for bad in [np.ones(4), np.full(5, np.nan), np.ones((5, 1))]:
            with self.assertRaises(ValueError):
                calibration(a, bad, CFG)

    def test_correct_entire_corpus_before_truncation(self):
        raw = np.array([9.0, 8.0, 7.0, 6.0, 5.0])
        center = raw - np.array([8.0, 0.0, 1.0, 0.0, 5.0])
        text = (np.array([4, 3, 2]), np.array([0.9, 0.8, 0.7]))
        lex = np.arange(5)
        _, w, results = retrieve(raw, center, text, lex, CFG, controls=True)
        self.assertEqual(set(results["visual.locked_correlation"][0]), {0, 1, 2})
        self.assertIn(3, results["visual.correlation"][0])
        expected = raw - w * (raw - center)
        cols, values = results["visual.correlation"]
        np.testing.assert_allclose(values, expected[cols])
        # The text head can change the combined ranking but never the image strength.
        _, w2, other = retrieve(raw, center, (lex[:3], text[1]), lex, CFG)
        self.assertEqual(w, w2)
        np.testing.assert_array_equal(cols, other["visual.correlation"][0])
        np.testing.assert_array_equal(results["text"][0], text[0])

    def test_lexical_ties_and_missing_branch(self):
        lexical = np.array([2, 1, 0, 3, 4])
        image = np.array([0, 1, 2])
        text = np.array([1, 0, 4])
        scores = merge(image, text, lexical, CFG)
        for method in ("log", "rrf"):
            self.assertEqual(scores[method][0].tolist(), [1, 0, 2, 4])
        self.assertAlmostEqual(scores["log"][1][0], 0.5 * (np.log(4) + np.log(2)))
        self.assertAlmostEqual(scores["log"][1][-1], 0.5 * np.log(4 / 3))
        self.assertAlmostEqual(scores["rrf"][1][-1], 0.5 / 63)
        self.assertEqual(ranked(np.ones(5), lexical, 2)[0].tolist(), [2, 1])
        for bad in [np.array([1, 1, 1]), np.array([0, 1, -1]), np.array([1, 2, 5]), np.array([1])]:
            with self.assertRaises(ValueError):
                merge(image, bad, lexical, CFG)

    def test_return_pdf_and_omit_absent_vote(self):
        names = np.array(["A_10K_2024_8.jpg", "B_10K_2023_15.jpg", "C_10K_2022_1.jpg"])
        arms = {
            "visual.correlation": ([0, 1], None),
            "text": ([2, 1], None),
            "log.correlation": ([1, 2], [1.0, 0.5]),
        }
        hits = explain(names, arms, CFG)
        self.assertEqual(hits[0]["pdf_page"], 15)
        self.assertTrue(hits[0]["pdf"].endswith("/B_10K_2023.pdf"))
        self.assertIsNone(hits[1]["visual_rank"])
        self.assertEqual(hits[1]["text_rank"], 1)


if __name__ == "__main__":
    unittest.main()
