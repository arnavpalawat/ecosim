"""Put tests/helpers on sys.path so shared fakes import as ``ecosim_fakes``, unambiguously (``tests`` is not a package)."""
import sys
from pathlib import Path

_HELPERS = str(Path(__file__).resolve().parent / "helpers")
if _HELPERS not in sys.path:
    sys.path.insert(0, _HELPERS)
