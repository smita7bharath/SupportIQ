"""Top-level package namespace."""

import importlib
import sys

# Allow both `supportiq.*` and `src.supportiq.*` imports.
if "supportiq" not in sys.modules:
    sys.modules["supportiq"] = importlib.import_module("src.supportiq")
