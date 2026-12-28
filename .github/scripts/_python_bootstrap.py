"""Make the shared process handler available to directly executed CI scripts."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
root = str(Path(__file__).resolve().parents[2])
if root not in sys.path:
    sys.path.insert(0, root)
