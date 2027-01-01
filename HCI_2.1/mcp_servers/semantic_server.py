#!/usr/bin/env python3
"""
MCP Server 2: `hci-semantic-mcp` (VLM / OCR Scale, Room Semantics & IFC Psets).

Integrates:
  - logic/floor_plan_analyzer.py
  - logic/room_text_mapper.py
  - logic/image_metadata.py
  - logic/scale_calibration.py
  - logic/ifc_properties.py
"""
from __future__ import annotations

import json
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from logic.dataset_io import ensure_dataset_dirs, label_train_path, metadata_dir, resolve_image_for_basename
from logic.floor_plan_analyzer import (
    estimate_scale_from_dimensions,
    estimate_scale_from_yolo_doors,
)
from logic.ifc_properties import IFC_SCHEMA, MATERIALS, get_default_pset, get_schema, validate_pset
from logic.image_metadata import build_metadata_from_gemini, load_metadata, save_metadata
from logic.room_text_mapper import map_text_annotations
from logic.scale_calibration import DEFAULT_MPP, load_scale, save_scale
from mcp_servers.common import MCPServerApp, MCPToolError, resolve_default_dataset_dir, validate_basename


def _probe_image_wh(img_path: Path | None) -> tuple[int, int] | None:
    """Read (W, H) from PNG/JPEG header or OpenCV without requiring cv2."""
    if img_path is None or not img_path.is_file():
        return None
    try:
        head = img_path.read_bytes()[:32]
        if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        pass
    try:
        import cv2

        im = cv2.imread(str(img_path))
        if im is not None:
            h, w = im.shape[:2]
            return int(w), int(h)
    except Exception:
        pass
    return None


def create_semantic_mcp_server(dataset_dir: str | Path | None = None) -> MCPServerApp:
    ds_dir = Path(dataset_dir) if dataset_dir else resolve_default_dataset_dir()
    ensure_dataset_dirs(ds_dir)

    server = MCPServerApp(
        "hci-semantic-mcp",
        description="Dimension & door-prior scale calibration, room-to-Uniclass mapping, and IFC4 Pset management.",
    )

    @server.tool(
        name="calibrate_scale_auto",
        description="Infer and persist meters_per_pixel via explicit value, dimension annotations, or YOLO door-width prior.",
        required_scope="semantic:write",
    )
    def calibrate_scale_auto(
        basename: str,
        explicit_mpp: float | None = None,
        annotations: list[dict[str, Any]] | None = None,
        image_wh: list[int] | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        validate_basename(basename)

        if explicit_mpp is not None and float(explicit_mpp) > 0:
            mpp = float(explicit_mpp)
            out = {
                "ok": True,
                "basename": basename,
                "meters_per_pixel": mpp,
                "source": "request",
                "confidence": "high",
            }
            if persist:
                save_scale(ds_dir, basename, [0.0, 0.0], [1.0 / mpp, 0.0], 1.0, image_wh=image_wh, source="request")
            return out

        existing = load_scale(ds_dir, basename)
        if existing and float(existing.get("meters_per_pixel", 0)) > 0 and not annotations:
            src = str(existing.get("source") or "saved")
            return {
                "ok": True,
                "basename": basename,
                "meters_per_pixel": float(existing["meters_per_pixel"]),
                "source": src,
                "confidence": "high" if src in ("request", "manual_ui", "dimension_ocr") else "medium",
            }

        # 1. Try architectural dimension callouts first
        if annotations:
            mapped = map_text_annotations(annotations)
            dim_est = estimate_scale_from_dimensions(mapped["dimensions"])
            if dim_est:
                if persist:
                    save_scale(
                        ds_dir,
                        basename,
                        [0.0, 0.0],
                        [1.0 / dim_est["meters_per_pixel"], 0.0],
                        1.0,
                        image_wh=image_wh,
                        source=dim_est["source"],
                    )
                return {"ok": True, "basename": basename, **dim_est}

        # 2. Fall back to YOLO door-width prior (~0.90 m per door)
        lbl_path = label_train_path(ds_dir, basename)
        img_path = resolve_image_for_basename(ds_dir, basename)
        wh = tuple(image_wh) if image_wh and len(image_wh) == 2 else _probe_image_wh(img_path)
        if lbl_path.is_file() and wh:
            lines = lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            door_est = estimate_scale_from_yolo_doors(lines, int(wh[0]), int(wh[1]))
            if door_est:
                if persist:
                    save_scale(
                        ds_dir,
                        basename,
                        [0.0, 0.0],
                        [1.0 / door_est["meters_per_pixel"], 0.0],
                        1.0,
                        image_wh=[int(wh[0]), int(wh[1])],
                        source=door_est["source"],
                    )
                return {"ok": True, "basename": basename, **door_est}

        # 3. Safe fallback
        return {
            "ok": True,
            "basename": basename,
            "meters_per_pixel": DEFAULT_MPP,
            "source": "default_fallback",
            "confidence": "low",
        }

    @server.tool(
        name="map_rooms_and_dimensions",
        description="Classify OCR/VLM text annotations into Uniclass 2015 IfcSpace rooms and metric dimensions, and persist metadata.",
        required_scope="semantic:write",
    )
    def map_rooms_and_dimensions(
        basename: str,
        annotations: list[dict[str, Any]],
        source: str = "gemini_vlm",
    ) -> dict[str, Any]:
        validate_basename(basename)
        mapped = map_text_annotations(annotations)
        meta = build_metadata_from_gemini(
            basename,
            {
                "rooms": mapped["rooms"],
                "dimensions": mapped["dimensions"],
                "provider": source,
            },
        )
        meta["source"] = source
        saved_path = save_metadata(basename, ds_dir, meta)
        return {
            "ok": True,
            "basename": basename,
            "rooms": mapped["rooms"],
            "dimensions": mapped["dimensions"],
            "metadata_path": str(saved_path),
        }

    @server.tool(
        name="populate_ifc_psets",
        description="Validate and save IFC4 Property Sets (Psets) for a floor-plan element using logic/ifc_properties.py.",
        required_scope="semantic:write",
    )
    def populate_ifc_psets(
        basename: str,
        cls_name: str,
        idx: int = 1,
        subtype: str = "",
        psets: dict[str, Any] | None = None,
        material: str = "",
        color: str = "",
        dimensions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        validate_basename(basename)
        schema = get_schema(cls_name)
        if not schema:
            raise MCPToolError(f"Unknown IFC schema class: {cls_name}", code="unknown_ifc_class", status_code=400)

        merged_psets = get_default_pset(cls_name)
        for pset_name, props in (psets or {}).items():
            if isinstance(props, dict):
                merged_psets.setdefault(pset_name, {}).update(props)
        cleaned = validate_pset(cls_name, merged_psets)

        props_path = metadata_dir(ds_dir) / f"{basename}_ifc_props.json"
        props_path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if props_path.is_file():
            try:
                existing = json.loads(props_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}

        key = f"{cls_name}_{int(idx)}"
        existing[key] = {
            "cls_name": cls_name,
            "idx": int(idx),
            "ifc_class": schema.get("ifc_class", "IfcBuildingElement"),
            "subtype": subtype,
            "psets": cleaned,
            "material": material,
            "color": color,
            "dimensions": dict(dimensions or {}),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        props_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "ok": True,
            "basename": basename,
            "key": key,
            "ifc_class": existing[key]["ifc_class"],
            "props_path": str(props_path),
            "psets": cleaned,
        }

    @server.resource(
        "hci://ifc/schema/{cls_name}",
        name="ifc_class_schema",
        description="IFC4 property set schema and defaults for an architectural class.",
        mime_type="application/json",
        required_scope="semantic:read",
    )
    def read_ifc_schema_resource(cls_name: str) -> dict[str, Any]:
        schema = get_schema(cls_name)
        if not schema:
            raise MCPToolError(f"No IFC schema for {cls_name}", code="unknown_ifc_class", status_code=404)
        return {"cls_name": cls_name, "schema": schema, "defaults": get_default_pset(cls_name), "materials": MATERIALS}

    @server.resource(
        "hci://metadata/{basename}",
        name="floorplan_metadata",
        description="Stored semantic metadata JSON for a floor plan.",
        mime_type="application/json",
        required_scope="semantic:read",
    )
    def read_metadata_resource(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        return load_metadata(basename, ds_dir)

    @server.resource(
        "hci://scale/{basename}",
        name="scale_calibration",
        description="Stored meters_per_pixel scale calibration JSON.",
        mime_type="application/json",
        required_scope="semantic:read",
    )
    def read_scale_resource(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        return load_scale(ds_dir, basename) or {
            "basename": basename,
            "meters_per_pixel": DEFAULT_MPP,
            "source": "default_fallback",
        }

    return server


if __name__ == "__main__":
    create_semantic_mcp_server().run_cli()
