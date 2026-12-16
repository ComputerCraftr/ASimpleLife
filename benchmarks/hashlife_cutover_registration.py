#!/usr/bin/env python3
"""Compatibility CLI; the implementation lives in benchmarks/drivers."""

from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    runpy.run_path(str(directory / "compat.py"))["rewrite_legacy_inputs"]()
    sys.path.insert(0, str(directory.parent))
    runpy.run_module(
        "benchmarks.drivers." + Path("hashlife_cutover_registration.py").stem,
        run_name="__main__",
    )
