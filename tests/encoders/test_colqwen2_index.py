"""CPU-only integrity and resume tests for the ColQwen2 index."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_colqwen2 as build
from build_colqwen2 import encode_batch
from check_colqwen2 import validate


class IndexTest(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.out = root / "index"
        self.out.mkdir()
        self.args = SimpleNamespace(raw=root, model=root, out=self.out, batch=2)
        self.rows = [
            {"filename": f"ABC_10K_{year}.pdf", "pages": 3, "sha256": str(year)} for year in (2022, 2023)
        ]
        self.paths = []

        def render(raw, row, folder):
            folder.mkdir()
            images = [folder / f"p-{i}.jpg" for i in range(1, row["pages"] + 1)]
            for path in images:
                path.touch()
            return images

        def encode(model, paths):
            self.paths.extend(paths)
            return [
                torch.nn.functional.one_hot(torch.tensor([i, i + 1]), num_classes=128).to(torch.bfloat16)
                for i in range(len(paths))
            ]

        (root / "model.safetensors").write_bytes(b"stub")
        stack.enter_context(patch.object(build, "WEIGHTS", build.digest(root / "model.safetensors")))
        stack.enter_context(patch("check_colqwen2.WEIGHTS", build.WEIGHTS))
        stack.enter_context(patch.object(build, "corpus", return_value=self.rows))
        stack.enter_context(patch.object(build.subprocess, "check_output", return_value="test Poppler"))
        stack.enter_context(patch.object(build, "render", render))
        stack.enter_context(patch.object(build, "prepare", lambda proc, paths: paths))
        stack.enter_context(patch.object(build, "encode_batch", encode))
        processor = SimpleNamespace(image_processor=None)
        stack.enter_context(patch.object(build, "load_encoder", return_value=(processor, None)))
        stack.enter_context(
            patch.multiple(
                torch.cuda,
                is_available=lambda: True,
                get_device_name=lambda: "test",
                get_device_properties=lambda _: SimpleNamespace(total_memory=1),
                synchronize=lambda: None,
                max_memory_allocated=lambda: 0,
            )
        )
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_resume_and_verify(self):
        stop = self.out / "STOP"
        stop.touch()
        self.assertEqual(build.build(self.args, {}), "stopped")
        self.assertEqual(len(self.paths), 3)
        self.assertFalse(validate(self.out, self.rows, partial=True)["complete"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate(self.out, self.rows)
        stop.unlink()
        self.assertEqual(build.build(self.args, {}), "complete")
        self.assertEqual(validate(self.out, self.rows)["pages"], 6)
        self.assertEqual(len(self.paths), 6)
        self.assertEqual(build.build(self.args, {}), "complete")
        self.assertEqual(len(self.paths), 6)

    def test_corrupt_shard_rebuilt_alone(self):
        build.build(self.args, {})
        shard = self.out / "shards/ABC_10K_2022.safetensors"
        shard.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate(self.out, self.rows)
        self.paths.clear()
        build.build(self.args, {})
        self.assertEqual([p.parent.name for p in self.paths], ["ABC_10K_2022"] * 3)
        self.assertTrue(validate(self.out, self.rows)["complete"])

    def test_config_change_rejected(self):
        build.build(self.args, {})
        (self.args.model / "preprocessor_config.json").write_text(json.dumps({"max_pixels": 1}))
        with self.assertRaisesRegex(ValueError, "settings changed"):
            build.build(self.args, {})

    def test_batch_change_rejected(self):
        build.build(self.args, {})
        self.args.batch = 4
        with self.assertRaisesRegex(ValueError, "settings changed"):
            build.build(self.args, {})

    def test_temporary_file_lock_retried(self):
        tmp = MagicMock()
        tmp.replace.side_effect = [PermissionError("busy"), None]
        with patch.object(build.time, "sleep") as sleep:
            build.publish(tmp, self.out / "index.json")
        self.assertEqual(tmp.replace.call_count, 2)
        sleep.assert_called_once()

    def test_locked_progress_is_nonfatal_but_catalogue_is_required(self):
        with patch.object(build.time, "sleep"), patch.object(
            Path, "replace", side_effect=PermissionError("busy")
        ):
            build.report_progress(self.out, {"phase": "encoding"})
            with self.assertRaises(PermissionError):
                build.write_json(self.out / "index.json", {})

    def test_invalid_vector_stops_before_save(self):
        fake_model = MagicMock()
        fake_model.return_value.embeddings = torch.full((1, 2, 128), float("nan"), dtype=torch.bfloat16)
        batch = MagicMock()
        batch.__getitem__.side_effect = {
            "attention_mask": torch.ones(1, 2),
            "pixel_values": torch.ones(1),
        }.__getitem__
        batch.to.return_value = {}
        with self.assertRaisesRegex(ValueError, "non-finite"):
            encode_batch(fake_model, batch)


if __name__ == "__main__":
    unittest.main()
