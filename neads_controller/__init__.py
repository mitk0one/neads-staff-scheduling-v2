"""NEADS as a controller that selects the next improvement action (section 21.2.7)."""
import sys
from pathlib import Path

# The NEADS library keeps its original package name (neat_custom).
_LIBRARY = str(Path(__file__).resolve().parents[1] / "custom_neat")
if _LIBRARY not in sys.path:
    sys.path.insert(0, _LIBRARY)
