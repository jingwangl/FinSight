"""Small CPU checks for query batching, ranking and metric conventions."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from run_colqwen2 import maxsim, pack_queries, scan_id
from evaluate_colqwen2 import rank, score_task


class BaselineTests(unittest.TestCase):
    def test_batched_maxsim_matches_individual_queries(self):
        gen = torch.Generator().manual_seed(9)
        q = [torch.randn(n, 8, generator=gen) for n in (3, 1, 2, 9, 2)]
        p = torch.randn(7, 13, 8, generator=gen)
        expected = torch.stack([(v @ p.transpose(1, 2)).amax(-1).sum(-1) for v in q])
        for budget in [1, 6, 2048]:
            packed = pack_queries(q, "cpu", budget)
            actual = torch.cat([maxsim(packed, pages) for pages in p.split(3)], dim=1)
            torch.testing.assert_close(actual, expected)

    def test_query_padding_does_not_change_negative_scores(self):
        q = [torch.ones(n, 3) for n in (2, 5, 1)]
        pages = -torch.ones(2, 4, 3)
        got = maxsim(pack_queries(q, "cpu"), pages)
        self.assertEqual(got.tolist(), [[-6.0, -6.0], [-15.0, -15.0], [-3.0, -3.0]])

    def test_ties_by_page_id(self):
        ids = ["Z.jpg", "C.jpg", "A.jpg", "B.jpg"]
        order = rank(np.array([0.7, 0.8, 0.7, 0.7]), np.argsort(ids))
        self.assertEqual([ids[i] for i in order], ["C.jpg", "A.jpg", "B.jpg", "Z.jpg"])

    def test_cache_is_order_and_task_specific(self):
        meta = {"sha256": "same"}
        a = {"FV/1": "a", "NR/1": "b"}
        b = {"NR/1": "b", "FV/1": "a"}
        self.assertNotEqual(scan_id(a, meta), scan_id(b, meta))
        self.assertNotEqual(scan_id(a, meta), scan_id({"CG/1": "a", "NR/1": "b"}, meta))

    def test_equal_weight_per_question_and_delta_in_points(self):
        top = [f"p{i}.jpg" for i in range(10)]
        cases = [({"p0.jpg"}, top), ({"p7.jpg", "p10.jpg", "p11.jpg", "p12.jpg"}, top)]
        result = score_task(cases, 50.0, lambda x: {"Recall@10": 0.625})
        self.assertEqual(result["complete"], 1)
        self.assertEqual(result["hit"], 2)
        self.assertEqual(result["delta_pp"], 12.5)
        with self.assertRaisesRegex(ValueError, "official"):
            score_task(cases, 50.0, lambda x: {"Recall@10": 0.4})

    def test_duplicate_candidates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            score_task([({"p1.jpg"}, ["p1.jpg"] * 10)], 0, None)


if __name__ == "__main__":
    unittest.main()
