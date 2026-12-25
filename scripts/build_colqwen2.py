"""Build a resumable ColQwen2 late-interaction index over the FinMRAGBench PDFs."""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/finmragbench"
MODEL = ROOT / "models/colqwen2-v1.0-hf"
OUT = ROOT / "data/indexes/colqwen2-v1.0-hf-200dpi-bf16"
WEIGHTS = "2f6dbf32fc2db5b045d74ae73b148425d6e03cc1106a047cdcc7e72b6dc53aba"
MANIFEST = "8a26fcb8cbbd1cceb38b000b27de73c3a9f92ea3b7605a66f1538467be1538ab"
# Same PDFs and page numbering, with just the fields used by this project.
COMPACT_MANIFEST = "8e5f849ccb78d7782333c955388b13e46b9ea481be57fe94cbd0c3c97aaa7659"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(tmp, path):
    # Windows readers can briefly deny replacement of an open file.
    for attempt in range(9):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(0.025 * 2 ** attempt, 1))


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    publish(tmp, path)


def report_progress(root, state):
    # This snapshot is for display only. A locked snapshot must not stop the build.
    # Failure to commit a shard or index.json still propagates to the caller.
    try:
        write_json(root / "progress.json", state)
    except OSError as err:
        log(f"Progress snapshot temporarily unavailable: {err}")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message):
    print(now(), message, flush=True)


@contextmanager
def run_lock(out):
    # A file lock goes away even if a GPU or driver failure kills the worker.
    with (out / "build.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.name == "nt":
            # Only inhibit idle system sleep while this thread is alive. Leave display and user actions alone.
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
                log("Warning: unable to request idle sleep prevention")
        try:
            yield
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def corpus(raw):
    manifest = raw / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Run scripts/prepare_pages.py after downloading pdf/.")
    if digest(manifest) not in (MANIFEST, COMPACT_MANIFEST):
        raise ValueError("Unexpected FinMRAGBench manifest")
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    if len({r["filename"] for r in rows}) != 723 or sum(r["pages"] for r in rows) != 96549:
        raise ValueError("Invalid corpus size")
    # Preserve the historical scan order. These are not filters on retrieval.
    return sorted(
        rows,
        key=lambda r: (
            r["ticker"] not in {"MCD", "SBUX", "YUM"},
            abs(r["filename_year"] - 2023),
            r["filename"],
        ),
    )


def load_encoder(folder):
    import torch
    from transformers import ColQwen2ForRetrieval, ColQwen2Processor

    processor = ColQwen2Processor.from_pretrained(folder, local_files_only=True, use_fast=True)
    model, info = ColQwen2ForRetrieval.from_pretrained(
        folder,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(info)
    if sys.platform == "win32" and torch.version.hip:
        # One non-overlapping 3D kernel covers each complete patch. The same weights
        # as a linear map avoid the Windows MIOpen convolution cache issue.
        patch = model.vlm.visual.patch_embed
        conv = patch.proj
        shape = (patch.temporal_patch_size, patch.patch_size, patch.patch_size)
        if (
            conv.kernel_size != shape
            or conv.stride != shape
            or conv.bias is not None
            or any(conv.padding)
            or conv.groups != 1
            or any(i != 1 for i in conv.dilation)
        ):
            raise RuntimeError("Unexpected patch projection")
        linear = torch.nn.Linear(
            conv.weight[0].numel(), conv.out_channels, bias=False, dtype=conv.weight.dtype, device="meta"
        )
        linear.weight = torch.nn.Parameter(conv.weight.flatten(1), requires_grad=False)
        model.vlm.visual.patch_embed = linear
    return processor, model.eval().to("cuda")


def render(raw, row, folder):
    path = raw / row["path"]
    if path.stat().st_size != row["size_bytes"] or digest(path) != row["sha256"]:
        raise ValueError(f"PDF checksum mismatch: {path.name}")
    folder.mkdir()
    subprocess.run(
        ["pdftoppm", "-r", "200", "-jpeg", "-jpegopt", "quality=75", str(path), str(folder / "p")],
        check=True,
        timeout=600,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    paths = sorted(folder.glob("p-*.jpg"), key=lambda p: int(p.stem[2:]))
    if [int(p.stem[2:]) for p in paths] != list(range(1, row["pages"] + 1)):
        raise ValueError(f"Incomplete render: {path.name}")
    return paths


def prepare(processor, files):
    from PIL import Image

    images = []
    for path in files:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return processor.process_images(images)


def encode_batch(model, batch):
    import torch

    with torch.inference_mode():
        mask = batch["attention_mask"].bool()
        batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
        result = model(**batch.to("cuda"), use_cache=False).embeddings.cpu()
        if result.dtype != torch.bfloat16 or result.shape[-1] != 128 or result.shape[:2] != mask.shape:
            raise ValueError("Unexpected ColQwen2 embedding dimensions")
        vectors = [v[m].contiguous() for v, m in zip(result, mask, strict=True)]
        norms = torch.cat(vectors).float().norm(dim=-1)
        if not all(len(v) for v in vectors) or not torch.all((norms - 1).abs() < 0.02):
            raise ValueError("Empty, non-finite or unnormalised vector")
        return vectors


def build(args, state):
    import torch
    import transformers
    from safetensors.torch import save_file
    from PIL import __version__ as pillow

    if not torch.cuda.is_available():
        raise RuntimeError("No ROCm/CUDA device visible to PyTorch")
    torch.set_num_threads(4)
    state["device"] = torch.cuda.get_device_name()
    state["vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
    log(f"GPU {state['device']} | {state['vram_gib']} GiB | torch {torch.__version__}")
    rows = corpus(args.raw)
    if digest(args.model / "model.safetensors") != WEIGHTS:
        raise ValueError("Unexpected ColQwen2 weights")
    config = dict(
        model="vidore/colqwen2-v1.0-hf",
        weights=WEIGHTS,
        manifest=MANIFEST,
        files={p.name: digest(p) for p in sorted(args.model.glob("*.json"))},
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        pillow=pillow,
        dpi=200,
        jpeg_quality=75,
        dtype="BF16",
        dim=128,
        poppler=subprocess.check_output(["pdftoppm", "-v"], stderr=subprocess.STDOUT, text=True).splitlines()[
            0
        ],
        attention="sdpa",
        fast_processor=True,
        page_base=1,
        format=1,
    )
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = args.out
    shards = root / "shards"
    shards.mkdir(exist_ok=True)
    catalogue = root / "index.json"
    index = {"config": config, "signature": signature, "batch": args.batch, "reports": {}}
    if catalogue.exists():
        index = json.loads(catalogue.read_bytes())
        # The initial 605 reports predate the batch field and were encoded in fours.
        index.setdefault("batch", 4)
        if index["signature"] != signature or index["config"] != config or index["batch"] != args.batch:
            raise ValueError("Index settings changed. Use a different --out directory.")
    entries = index["reports"]
    todo = []
    state.update(
        total_reports=len(rows),
        total_pages=sum(r["pages"] for r in rows),
        signature=signature,
        phase="checking",
    )
    for row in rows:
        key = Path(row["filename"]).stem
        record = entries.get(key)
        path = shards / f"{key}.safetensors"
        if (
            record
            and record["pdf_sha256"] == row["sha256"]
            and record["pages"] == row["pages"]
            and path.is_file()
            and digest(path) == record["sha256"]
        ):
            continue
        entries.pop(key, None)
        todo.append(row)
    state["saved_pages"] = sum(r["pages"] for r in entries.values())
    state["saved_reports"] = len(entries)
    log(f"Verified {len(entries)} reports | pending {len(todo)}")
    write_json(catalogue, index)
    if not todo:
        return "complete"
    state["phase"] = "loading"
    report_progress(root, state)
    processor, model = load_encoder(args.model)
    torch.cuda.synchronize()
    started = time.perf_counter()
    initial = state["saved_pages"]
    batch_size = args.batch
    log(f"ColQwen2 ready | {type(processor.image_processor).__name__} | batch {batch_size}")

    def update(key, part, count):
        elapsed = time.perf_counter() - started
        done = state["saved_pages"] + part
        speed = (done - initial) / elapsed
        remaining = max(0, state["total_pages"] - done) / speed
        eta = datetime.now().astimezone() + timedelta(seconds=remaining)
        state.update(
            phase="encoding",
            updated=now(),
            current=key,
            current_page=part,
            current_total=count,
            batch=batch_size,
            pages_per_sec=round(speed, 3),
            eta=eta.isoformat(timespec="seconds"),
            remaining_seconds=round(remaining),
            peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        )
        report_progress(root, state)
        step = f"{part}/{count}" if count else "saved"
        log(f"{key} {step} | {done}/{state['total_pages']} | {speed:.2f} pages/s | ETA {state['eta']}")

    with tempfile.TemporaryDirectory(dir=root) as work, ThreadPoolExecutor(1) as raster, ThreadPoolExecutor(
        1
    ) as prep:

        def prefetch(row):
            return raster.submit(render, args.raw, row, Path(work) / Path(row["filename"]).stem)

        pending = prefetch(todo[0])
        for pos, row in enumerate(todo):
            key = Path(row["filename"]).stem
            paths = pending.result()
            if pos + 1 < len(todo):
                pending = prefetch(todo[pos + 1])
            vectors = {}
            i = 0
            ready = prep.submit(prepare, processor, paths[:batch_size])
            while i < len(paths):
                batch = ready.result()
                end = min(i + batch_size, len(paths))
                if end < len(paths):
                    ready = prep.submit(prepare, processor, paths[end : end + batch_size])
                # Batch size affects BF16 rankings. Never silently switch it mid-index.
                outputs = encode_batch(model, batch)
                if len(outputs) != end - i:
                    raise ValueError("Missing vectors in batch")
                for j, vector in enumerate(outputs, i + 1):
                    vectors[f"{key}_{j}.jpg"] = vector
                if i == 0 or end // 32 != i // 32:
                    update(key, end, len(paths))
                i = end
            if len(vectors) != row["pages"]:
                raise ValueError(f"Page count mismatch: {key}")
            path = shards / f"{key}.safetensors"
            tmp = path.with_suffix(".partial")
            save_file(
                vectors, tmp, metadata={"weights": WEIGHTS, "pdf": row["sha256"], "signature": signature}
            )
            publish(tmp, path)
            entries[key] = dict(
                pages=len(vectors),
                pdf_sha256=row["sha256"],
                sha256=digest(path),
                tokens=sum(len(v) for v in vectors.values()),
                bytes=path.stat().st_size,
                file=path.relative_to(root).as_posix(),
            )
            write_json(catalogue, index)
            state["saved_pages"] += len(vectors)
            state["saved_reports"] = len(entries)
            update(key, 0, 0)
            for path in paths:
                path.unlink()
            if (root / "STOP").exists() and pos + 1 < len(todo):
                return "stopped"
    return "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        if (args.out / "STOP").exists():
            parser.error("Remove the STOP file before resuming.")
        state = dict(
            phase="starting",
            started=now(),
            pid=os.getpid(),
            command=sys.argv,
            script_sha256=digest(Path(__file__)),
            python=sys.version.split()[0],
        )
        log(f"Starting build, PID {os.getpid()}")
        report_progress(args.out, state)
        try:
            phase = build(args, state)
            if phase == "complete" and (state["saved_pages"], state["saved_reports"]) != (96549, 723):
                raise ValueError("Incomplete index")
            state.update(phase=phase, updated=now())
            log(f"{phase}: {state['saved_pages']} pages, {state['saved_reports']} reports")
        except BaseException as err:
            state.update(phase="error", updated=now(), error=repr(err))
            traceback.print_exc()
            raise
        finally:
            report_progress(args.out, state)


if __name__ == "__main__":
    main()
