"""Load generated dataset annotations and manifests."""

from __future__ import annotations

import json
from pathlib import Path

from src.schemas import GroundTruthDocument, ManifestEntry


def load_ground_truths(data_dir: Path | str) -> dict[str, GroundTruthDocument]:
    gt_dir = Path(data_dir) / "ground_truth"
    docs: dict[str, GroundTruthDocument] = {}
    for path in sorted(gt_dir.glob("DOC-*.json")):
        gt = GroundTruthDocument(**json.loads(path.read_text(encoding="utf-8")))
        docs[gt.document_id] = gt
    return docs


def load_manifest(data_dir: Path | str) -> list[ManifestEntry]:
    manifest_path = Path(data_dir) / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [ManifestEntry(**item) for item in raw]
