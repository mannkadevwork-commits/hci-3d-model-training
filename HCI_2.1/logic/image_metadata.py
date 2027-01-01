#!/usr/bin/env python3
"""
Structured floor-plan metadata persistence for HCI_2.1.

Upgraded from placeholder stubs to persist real OCR, dimension/scale,
room-to-Uniclass mapping, and Gemini/VLM semantic analysis results.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_metadata_path(img_path: str | Path, dataset_dir: str | Path) -> Path:
    return Path(dataset_dir) / "metadata" / (Path(img_path).stem + ".json")


def metadata_exists(img_path: str | Path, dataset_dir: str | Path) -> bool:
    return get_metadata_path(img_path, dataset_dir).exists()


def load_metadata(img_path: str | Path, dataset_dir: str | Path) -> dict[str, Any]:
    path = get_metadata_path(img_path, dataset_dir)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_metadata(img_path: str | Path, dataset_dir: str | Path, data: dict[str, Any]) -> Path:
    path = get_metadata_path(img_path, dataset_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_metadata_from_ocr(
    img_path: str | Path,
    img: Any,
    ocr_seeds: list[dict[str, Any]] | None,
    room_names: dict[str, Any] | None,
    label_lines: list[str] | None,
    labelled: dict[str, Any] | None,
    h: int,
    w: int,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for k, v in (labelled or {}).items():
        if not str(k).startswith("_") and isinstance(v, list):
            counts[k] = len(v)
    return {
        "source": "semantic_ocr",
        "basename": Path(img_path).stem,
        "image_wh": [int(w), int(h)],
        "ocr_seeds": list(ocr_seeds or []),
        "rooms": dict(room_names or {}),
        "label_count": len(label_lines or []),
        "class_counts": counts,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def build_metadata_from_gemini(img_path: str | Path, gemini_data: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(gemini_data or {})
    return {
        "source": "gemini_vlm",
        "basename": Path(img_path).stem,
        "rooms": payload.get("rooms", []),
        "dimensions": payload.get("dimensions", []),
        "scale_estimate": payload.get("scale_estimate"),
        "elements": payload.get("elements", {}),
        "raw": payload,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def list_all_metadata(dataset_dir: str | Path) -> list[dict[str, Any]]:
    meta_dir = Path(dataset_dir) / "metadata"
    if not meta_dir.exists():
        return []
    res: list[dict[str, Any]] = []
    for p in sorted(meta_dir.glob("*.json")):
        if p.name.endswith("_scale.json") or p.name.endswith("_ifc_props.json"):
            continue
        summary: dict[str, Any] = {"file": p.name, "basename": p.stem}
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            summary["source"] = obj.get("source")
            summary["updated_at"] = obj.get("updated_at")
        except Exception:
            pass
        res.append(summary)
    return res
