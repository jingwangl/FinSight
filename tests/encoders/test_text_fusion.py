"""CPU checks for the page index, failure attribution, and rank fusion."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_text as build
from evaluate_fusion import diagnose, summarize
from evaluate_correlation_fusion import review
from run_text import rrf


class TextIndexTests(unittest.TestCase):
    def test_grouping_preserves_all_pages_and_ties(self):
        items = {
            "B": range(3200),
            "A": range(3200),
            "Z": range(3000),
            **{str(i): range(3) for i in range(20)},
        }
        groups = list(build.batches(items))
        self.assertEqual(groups[0], ["A", "B"])
        self.assertEqual(sorted(sum(groups, [])), sorted(items))
        for group in groups:
            self.assertLessEqual(len(group), 16)
            self.assertLessEqual(len(group) * len(items[group[0]]), 8192)
        for invalid in (0, 8193):
            with self.assertRaises(ValueError):
                list(build.batches({"page": range(invalid)}))

    def test_partial_resume_config_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            (root / "shards").mkdir()
            args = SimpleNamespace(model=root, out=root, pages=root)
            config = {"device": "cpu", "model": "fixture"}
            items = {"A": range(5000), "B": range(5000)}
            stop = root / "STOP"
            calls = []

            def fake_encode(model, tokenizer, inputs, keys):
                calls.extend(keys)
                if len(calls) == 1:
                    stop.touch()
                return torch.eye(1, build.DIM)

            stack.enter_context(
                patch.multiple(
                    build,
                    settings=lambda _: config,
                    tokenizer=lambda _: None,
                    SHARD_BATCHES=1,
                    encoder=lambda _: None,
                    encode=fake_encode,
                    page_tokens=lambda *_: (items, ["C"]),
                )
            )
            stack.enter_context(
                patch.multiple(torch.cuda, synchronize=lambda: None, max_memory_allocated=lambda: 0)
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(build.build(args, {"initial_shards": 0}), "stopped")
            self.assertEqual(calls, ["A"])
            stop.unlink()
            self.assertEqual(build.build(args, {"initial_shards": 1}), "complete")
            self.assertEqual(build.build(args, {"initial_shards": 2}), "complete")
            self.assertEqual(calls, ["A", "B"])
            info = json.loads((root / "index.json").read_bytes())
            self.assertEqual(info["empty_pages"], ["C"])
            config["model"] = "other"
            with self.assertRaisesRegex(ValueError, "settings"):
                build.build(args, {})
            config["model"] = "fixture"
            (root / "shards/0001.safetensors").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                build.build(args, {})

    def test_unit_vectors_required(self):
        for value in (0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                build.check_vectors(torch.full((1, 1024), value), 1)


class FusionTests(unittest.TestCase):
    def test_hand_calculation_and_tie(self):
        result = rrf(["Z", "B", "A"], ["A", "B", "Z"])
        self.assertEqual(result["pages"], ["A", "Z", "B"])
        self.assertEqual(result["scores"], [1 / 61 + 1 / 63, 1 / 61 + 1 / 63, 2 / 62])
        self.assertEqual(rrf(["Z"], ["A"])["pages"], ["A", "Z"])
        with self.assertRaises(ValueError):
            rrf(["A", "A"], [])

    def test_only_first_200_contribute(self):
        result = rrf([str(n) for n in range(202)], ["200"])
        self.assertNotIn("201", result["pages"])
        self.assertEqual(result["scores"][result["pages"].index("200")], 1 / 61)

    def test_joint_coverage_is_not_top_ten(self):
        v = [f"v{i}.jpg" for i in range(200)]
        t = [f"t{i}.jpg" for i in range(200)]
        rankings = dict(visual=v, text=t, rrf=rrf(v, t)["pages"])
        a = diagnose({v[0], t[0]}, rankings)
        b = diagnose({v[9]}, rankings)
        c = diagnose({"absent.jpg", t[11]}, rankings)
        self.assertEqual(a["text_only"], [t[0]])
        self.assertEqual(a["added_vs_visual"], [t[0]])
        self.assertEqual(b["lost_vs_visual"], [v[9]])
        self.assertEqual(c["missed_by_both_200"], ["absent.jpg"])
        # Hand-calculated targets keep this unit test independent of the upstream data checkout.
        expected = iter([0.5, 1 / 6, 1 / 3])
        summary = summarize([a, b, c], "NR", lambda rows: {"Recall@10": next(expected)})
        self.assertAlmostEqual(summary["methods"]["visual"]["recall_at_10"], 0.5)
        self.assertAlmostEqual(summary["methods"]["rrf"]["recall_at_10"], 1 / 3)
        self.assertEqual(summary["rrf_vs"]["visual"]["newly_complete"], 1)
        self.assertEqual(summary["rrf_vs"]["visual"]["lost_complete"], 1)
        self.assertEqual(summary["available_but_incomplete"], 1)
        self.assertEqual(summary["missing_from_union"], 1)

    def test_review_distinguishes_new_candidate_from_promotion(self):
        names = np.array([str(i) for i in range(20)])
        orders = {
            "visual.correlation": np.array([np.arange(12)]),
            "text": np.array([np.arange(1, 13)]),
            "log.correlation": np.array([[12, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11]]),
        }
        (row,) = review(
            ["NR/1"],
            {"NR/1": "Example"},
            {"NR/1": {"0", "10", "12", "13"}},
            names,
            orders,
            np.array([[0.3, 0.98]]),
            {"primary": "log.correlation"},
            {"NR/1": "a"},
            {"development": [0]},
        )
        self.assertEqual(row["added_vs_visual"], ["10", "12"])
        self.assertEqual(row["lost_vs_visual"], ["0"])
        self.assertEqual(row["added_outside_visual_200"], ["12"])
        self.assertEqual(row["missing_union"], ["13"])
        self.assertEqual(row["fused_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
