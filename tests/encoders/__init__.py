"""Optional CPU tests for the full model and benchmark stack."""
from importlib.util import find_spec
from unittest import SkipTest

missing = [name for name in ("torch", "safetensors", "transformers") if find_spec(name) is None]
if missing:
    raise SkipTest("Encoder tests require " + ", ".join(missing))
