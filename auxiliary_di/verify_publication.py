#!/usr/bin/env python3
"""Validate the additive source module and optional paired model asset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source_checks = 0
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        if not line:
            continue
        expected, relative = line.split("  ", 1)
        assert digest(root / relative) == expected, relative
        source_checks += 1
    result = {"source_checks": source_checks, "asset_checks": 0, "model_inference": False}
    if args.artifacts:
        identity = json.loads((root / "MODEL_PROVENANCE.json").read_text())
        weights = json.loads((args.artifacts / "WEIGHT_HASHES.json").read_text())
        for relative, expected in weights.items():
            assert digest(args.artifacts / relative) == expected, relative
        assert digest(args.artifacts / "best_classifier.weights.h5") == identity["original_di_weights_sha256"]
        assert digest(args.artifacts / "gen_20250108.ipynb") == identity["public_architecture_notebook_sha256"]
        assert digest(args.artifacts / "liup_qc_ranked.csv") == identity["public_length_reference_sha256"]
        result["asset_checks"] = len(weights) + 3
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
