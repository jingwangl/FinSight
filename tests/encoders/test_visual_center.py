"""CPU examples for the single-change visual centering comparison."""
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from score_visual_center import METHODS, digest, pack, score_batch, valid_shard, write_json
from correlation_retrieval import ranked
from run_colqwen2 import maxsim, pack_queries


class CenterTest(unittest.TestCase):
    def test_hand_example_all_tokens_vs_body(self):
        # Each token has scores [0.8,1] on A and [0,0.9] on B.
        q = torch.ones(13, 1)
        pages = torch.tensor([[[0.8], [1.0]], [[0.0], [0.9]]])
        values = score_batch(pack([q], "cpu"), pages)[:, 0, :]
        self.assertEqual(METHODS, ("original", "center", "body", "body_center"))
        torch.testing.assert_close(values, torch.tensor([[13.0, 11.7], [1.3, 5.85], [1.0, 0.9], [0.1, 0.45]]))

    def test_variable_lengths_ties_and_query_permutation(self):
        gen = torch.Generator().manual_seed(317)
        queries = [torch.randn(n, 16, generator=gen) for n in (26, 16, 31, 13, 26)]
        pages = torch.randn(11, 8, 16, generator=gen)
        actual = score_batch(pack(queries, "cpu"), pages)
        raw = maxsim(pack_queries(queries, "cpu"), pages)
        torch.testing.assert_close(actual[0], raw, rtol=0, atol=0)
        for i, q in enumerate(queries):
            for j, subset in [(0, q), (2, q[2:-10])]:
                centered = pages - pages.mean(dim=1, keepdim=True)
                by_patch = (subset @ centered.transpose(1, 2)).amax(-1).sum(-1)
                by_mean = actual[j, i] - pages.mean(dim=1) @ subset.sum(dim=0)
                torch.testing.assert_close(actual[j + 1, i], by_patch, atol=3e-5, rtol=1e-5)
                torch.testing.assert_close(actual[j + 1, i], by_mean, atol=3e-5, rtol=1e-5)

    def test_boundary_tie_uses_lexicographic_id(self):
        names = np.array(["C_2.jpg", "C_10.jpg", "A.jpg", "B.jpg", "Z.jpg"])
        values = np.array([-2.0, -2.0, -2.0, -2.0, -1.0])
        top, _ = ranked(values, np.argsort(np.argsort(names)), 4)
        self.assertEqual(names[top].tolist(), ["Z.jpg", "A.jpg", "B.jpg", "C_10.jpg"])

    def test_invalidated_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.npz"
            file.write_bytes(b"one")
            write_json(file.with_suffix(".json"), dict(signature="s", source="a", sha256=digest(file)))
            self.assertTrue(valid_shard(file, "s", {"sha256": "a"}))
            self.assertFalse(valid_shard(file, "s", {"sha256": "b"}))
            self.assertFalse(valid_shard(file, "t", {"sha256": "a"}))
            file.write_bytes(b"two")
            self.assertFalse(valid_shard(file, "s", {"sha256": "a"}))


if __name__ == "__main__":
    unittest.main()
