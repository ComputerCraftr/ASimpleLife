#!/usr/bin/env python3
"""Stage a bounded proof from Life's source-checked tile-layout importer.

The caller must authenticate both executable hashes before invoking this adapter.
No proof result is inferred from the staging receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

from verified_tooling.process import python_process as process
from verified_tooling.proof_import.projections import (
    StagedImport,
    Requirement,
    bind_semantics,
    digest,
    stage,
    verify_receipt,
)
from verified_tooling.proof_import.rust_syn import selected_callable_provenance

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/hashlife/tile_layout.rs"
SOURCE_SHA = "29e0dec9bb35f73a6109b835179017c7d436f06cd2dcb0f141d27ef45a5c5544"
SLICE_SHA = "b69a2c2ce3991dbb34b18de1fb8b5e3d56c110a0e2748516c46776c99f73ffb2"
TERM_SHA = "9c89df34d45a81eae80ba2f69eb8524a04e66fe85b27268d9886a0102cd7f6bf"
SOURCE_RECEIPT_SHA = "95ad2c59ed962efa239cbf50c8e466010fcc9112cf20497ce486e777f935a1cd"
LOWERING_SHA = "d1fb402ada339de92d59d0f53870f17ecfd9c6295baa52ac441abe325a63b252"
SEMANTIC_SHA = "9d1b66d98edc67d7e624429e6b79c2ba02847c9e34aee6c38683a4b09978c859"
TEMPLATE_SHA = "bc27379c13b38342245b57e84096350eaead0b7688cb22b2010fed46884988b1"
IDENTITY = "src/hashlife/tile_layout.rs::bit@494"
SEMANTIC_PREFIX = b"abbreviation rust_tile_bit :: "
TEMPLATE = b"""theory Life_Tile_Shared imports Main begin
{{SOURCE_PROJECTIONS}}
{{SEMANTIC_PROJECTION}}
lemma shared_tile_bit_range: "rust_tile_bit x y < 64"
proof -
  have x: "x mod 8 < 8" by simp
  have y: "y mod 8 < 8" by simp
  show ?thesis using x y by linarith
qed
lemma shared_tile_bit_last: "rust_tile_bit 7 7 = 63" by simp
end
"""


def _binary(path: Path, expected: str) -> Path:
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected)
        or path.is_symlink()
        or not path.is_file()
    ):
        raise ValueError("binary identity or path invalid")
    resolved = path.resolve(strict=True)
    with resolved.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("binary digest mismatch")
    return resolved


def assemble(
    source: bytes, syn_report: bytes, lowering: bytes
) -> tuple[StagedImport, StagedImport]:
    """Bind a source-checked Life lowering; this is not an Isabelle proof."""
    if digest(source) != SOURCE_SHA or digest(lowering) != LOWERING_SHA:
        raise ValueError("Life source or existing lowering changed")
    scoped = selected_callable_provenance(syn_report, source, IDENTITY)
    if (scoped.other_unresolved_calls, scoped.other_opaque_callables) != (1, 1):
        raise ValueError("unexpected out-of-scope syn observations")
    p = scoped.provenance
    requirement = Requirement(
        "imp_life_tile_bit",
        ("root", "callable[0]"),
        "RustCallable",
        "callable",
        SLICE_SHA,
        TERM_SHA,
    )
    source_stage = stage(
        source,
        p,
        b"{{PROJECTIONS}}",
        expected_source_path=SOURCE,
        expected_source_sha256=SOURCE_SHA,
        expected_language="rust",
        expected_adapter="syn",
        expected_adapter_version="4",
        expected_template_sha256=digest(b"{{PROJECTIONS}}"),
        requirements=(requirement,),
        selected=("imp_life_tile_bit",),
    )
    if lowering.count(SEMANTIC_PREFIX) != 1:
        raise ValueError("Life semantic projection absent or repeated")
    semantic = lowering[lowering.index(SEMANTIC_PREFIX) :]
    result = bind_semantics(
        source_stage,
        semantic,
        TEMPLATE,
        expected_source_receipt_sha256=SOURCE_RECEIPT_SHA,
        expected_semantic_sha256=SEMANTIC_SHA,
        expected_template_sha256=TEMPLATE_SHA,
    )
    verify_receipt(result, result.receipt, result.theory)
    return source_stage, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--syn", type=Path, required=True)
    parser.add_argument("--syn-sha256", required=True)
    parser.add_argument("--lowerer", type=Path, required=True)
    parser.add_argument("--lowerer-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    syn = _binary(args.syn, args.syn_sha256)
    lowerer = _binary(args.lowerer, args.lowerer_sha256)
    source = (ROOT / SOURCE).read_bytes()
    report: bytes = process.check_output(
        [str(syn), SOURCE, "fixture"], input=source, timeout=30
    )
    hol: bytes = process.check_output([str(lowerer)], timeout=30)
    _binary(syn, args.syn_sha256)
    _binary(lowerer, args.lowerer_sha256)
    source_stage, result = assemble(source, report, hol)
    parent = args.output.parent.resolve(strict=True)
    destination = parent / args.output.name
    if destination.exists() or destination.is_symlink():
        raise ValueError("output already exists")
    with tempfile.TemporaryDirectory(prefix=".life-import-", dir=parent) as temp:
        root = Path(temp)
        (root / "Life_Tile_Shared.thy").write_bytes(result.theory)
        (root / "source-receipt.json").write_bytes(source_stage.receipt)
        (root / "receipt.json").write_bytes(result.receipt)
        (root / "producer-identities.json").write_text(
            json.dumps(
                {
                    "synSha256": args.syn_sha256,
                    "lowererSha256": args.lowerer_sha256,
                    "proofChecked": False,
                },
                sort_keys=True,
            )
            + "\n"
        )
        if destination.exists() or destination.is_symlink():
            raise ValueError("output appeared during staging")
        root.rename(destination)


if __name__ == "__main__":
    main()
