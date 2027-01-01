#!/usr/bin/env python3
"""
MCP Server 1: `hci-vision-mcp` (Detection & Tiled Inference).

Wraps HCI_2.1's verified vision pipeline:
  - logic/dataset_io.py
  - auto_label.py
  - logic/yolo_inference.py
  - logic/window_inference.py
"""
from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
from typing import Any

from config.classes import CLASS_IDS, ID_TO_CLASS
from logic.dataset_io import (
    ensure_dataset_dirs,
    images_train_dir,
    is_allowed_image_name,
    label_train_path,
    marked_dir,
    resolve_image_for_basename,
    save_raw_image_bytes,
)
from mcp_servers.common import MCPServerApp, MCPToolError, resolve_default_dataset_dir, validate_basename


def _parse_label_counts(label_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not label_path.is_file():
        return counts
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            continue
        name = ID_TO_CLASS.get(cid, str(cid))
        counts[name] = counts.get(name, 0) + 1
    return counts


def create_vision_mcp_server(dataset_dir: str | Path | None = None) -> MCPServerApp:
    ds_dir = Path(dataset_dir) if dataset_dir else resolve_default_dataset_dir()
    ensure_dataset_dirs(ds_dir)

    server = MCPServerApp(
        "hci-vision-mcp",
        description="Floor-plan image ingestion, YOLO-seg detection, and tiled Window inference.",
    )

    @server.tool(
        name="resolve_active_model",
        description="Resolve active HCI_2.1 YOLO checkpoint path and source tag (read-only).",
        required_scope="vision:read",
        read_only=True,
    )
    def resolve_active_model() -> dict[str, Any]:
        try:
            from logic.yolo_inference import resolve_hci21_model

            path, source = resolve_hci21_model()
        except Exception as exc:
            # Lightweight fallback when cv2/ultralytics isn't installed locally
            hci_dir = Path(__file__).resolve().parent.parent
            candidate = hci_dir.parent / "best_hci21.pt"
            env_path = os.environ.get("HCI21_MODEL_PATH") or os.environ.get("HCI_MODEL_PATH") or ""
            if env_path and Path(env_path).is_file():
                path, source = env_path, "env:HCI21_MODEL_PATH"
            elif candidate.is_file():
                path, source = str(candidate), "best_hci21.pt"
            else:
                path, source = "", f"unavailable:{exc}"

        digest = None
        if path and Path(path).is_file():
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()

        return {
            "ok": bool(path),
            "model_available": bool(path),
            "model_path": path or None,
            "model_source": source,
            "sha256": digest,
        }

    @server.tool(
        name="ingest_floorplan",
        description="Validate and persist an uploaded floor-plan image into images_raw with unique naming.",
        required_scope="vision:write",
    )
    def ingest_floorplan(
        filename: str,
        image_base64: str | None = None,
        source_path: str | None = None,
        unique: bool = True,
    ) -> dict[str, Any]:
        if not filename or not is_allowed_image_name(filename):
            raise MCPToolError(
                f"Unsupported image filename: {filename}",
                code="invalid_request",
                status_code=400,
            )

        if source_path:
            sp = Path(source_path)
            if not sp.is_file():
                raise MCPToolError(f"source_path not found: {source_path}", code="image_missing", status_code=404)
            raw_bytes = sp.read_bytes()
        elif image_base64:
            try:
                raw_bytes = base64.b64decode(image_base64)
            except Exception as exc:
                raise MCPToolError(f"Invalid base64 image payload: {exc}", code="invalid_request") from exc
        else:
            raise MCPToolError("Either image_base64 or source_path is required.", code="invalid_request")

        if not raw_bytes:
            raise MCPToolError("Empty image payload.", code="invalid_request")
        if len(raw_bytes) > 50 * 1024 * 1024:
            raise MCPToolError("Image exceeds 50 MB limit.", code="payload_too_large", status_code=413)

        target_name = filename
        if unique:
            from datetime import datetime
            import uuid

            p = Path(filename)
            stem = (p.stem.strip() or "floorplan").replace("\\", "_").replace("/", "_").replace(" ", "_")
            stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)
            target_name = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{p.suffix.lower()}"

        saved = save_raw_image_bytes(ds_dir, target_name, raw_bytes)
        if saved is None:
            raise MCPToolError("Failed to save raw floor-plan image.", code="save_failed", status_code=500)

        return {
            "ok": True,
            "basename": saved.stem,
            "original_filename": filename,
            "stored_filename": saved.name,
            "stored_path": str(saved),
            "size_bytes": len(raw_bytes),
        }

    @server.tool(
        name="run_yolo_detection",
        description="Run HCI_2.1 YOLO-seg Wall/Door/Window detection and write YOLO-seg labels to labels/train.",
        required_scope="vision:write",
    )
    def run_yolo_detection(
        basename: str,
        model_override: str | None = None,
        run_window_tiles: bool = True,
        tile_grid_rows: int = 2,
        tile_grid_cols: int = 2,
        window_tile_conf: float = 0.03,
    ) -> dict[str, Any]:
        validate_basename(basename)
        img_path = resolve_image_for_basename(ds_dir, basename)
        if img_path is None:
            raise MCPToolError(f"No image found for basename '{basename}'", code="image_missing", status_code=404)

        import cv2
        import shutil
        from auto_label import contour_to_yolo_seg, draw_labelled_image
        from logic.yolo_inference import resolve_hci21_model, run_yolo_inference

        model_path = model_override
        model_src = "override"
        if not model_path:
            model_path, model_src = resolve_hci21_model()
        if not model_path or not Path(model_path).is_file():
            raise MCPToolError(
                "No HCI_2.1 YOLO model available. Set HCI21_MODEL_PATH or install best_hci21.pt.",
                code="model_unavailable",
                status_code=503,
            )

        img = cv2.imread(str(img_path))
        if img is None:
            raise MCPToolError(f"Unable to decode image: {img_path}", code="image_unreadable", status_code=422)

        labelled, _lines, used_model = run_yolo_inference(img, model_path=model_path)

        window_tiled_count = 0
        if run_window_tiles:
            try:
                import logic.window_inference as wi

                old_rows, old_cols, old_conf = wi.WINDOW_GRID_ROWS, wi.WINDOW_GRID_COLS, wi.WINDOW_TILE_CONF
                try:
                    wi.WINDOW_GRID_ROWS = max(1, int(tile_grid_rows))
                    wi.WINDOW_GRID_COLS = max(1, int(tile_grid_cols))
                    wi.WINDOW_TILE_CONF = float(window_tile_conf)
                    win_contours, _, _ = wi.run_window_inference(img, model_path=used_model)
                    labelled["Window"] = win_contours
                    window_tiled_count = len(win_contours)
                finally:
                    wi.WINDOW_GRID_ROWS, wi.WINDOW_GRID_COLS, wi.WINDOW_TILE_CONF = old_rows, old_cols, old_conf
            except Exception as exc:
                labelled["_window_tile_warning"] = str(exc)

        h, w = img.shape[:2]
        label_lines: list[str] = []
        for cls_name, contours in labelled.items():
            if cls_name.startswith("_") or not isinstance(contours, list):
                continue
            cid = CLASS_IDS.get(cls_name)
            if cid is None:
                continue
            for cnt in contours:
                line = contour_to_yolo_seg(cnt, w, h, cid)
                if line:
                    label_lines.append(line)

        lbl_path = label_train_path(ds_dir, basename)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

        train_img = images_train_dir(ds_dir) / img_path.name
        if not train_img.exists() and img_path != train_img:
            train_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(img_path), str(train_img))

        marked_path = marked_dir(ds_dir) / f"{basename}.jpg"
        marked_path.parent.mkdir(parents=True, exist_ok=True)
        draw_labelled_image(img, labelled, str(marked_path))

        counts = _parse_label_counts(lbl_path)
        return {
            "ok": True,
            "basename": basename,
            "model_path": used_model,
            "model_source": model_src,
            "image_wh": [w, h],
            "label_path": str(lbl_path),
            "marked_path": str(marked_path),
            "total_polygons": len(label_lines),
            "class_counts": counts,
            "window_tiled_count": window_tiled_count,
            "warning": labelled.get("_window_tile_warning"),
        }

    @server.tool(
        name="inspect_label_polygons",
        description="Summarize saved YOLO-seg polygons and class distribution for a basename (read-only).",
        required_scope="vision:read",
        read_only=True,
    )
    def inspect_label_polygons(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        lbl_path = label_train_path(ds_dir, basename)
        if not lbl_path.is_file():
            raise MCPToolError(f"Labels not found for '{basename}'", code="labels_missing", status_code=404)
        counts = _parse_label_counts(lbl_path)
        lines = [ln for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        return {
            "ok": True,
            "basename": basename,
            "label_path": str(lbl_path),
            "total_polygons": len(lines),
            "class_counts": counts,
        }

    @server.resource(
        "hci://labels/{basename}",
        name="yolo_labels",
        description="Raw YOLO-seg label file for a floor plan.",
        mime_type="text/plain",
        required_scope="vision:read",
    )
    def read_labels_resource(basename: str) -> str:
        validate_basename(basename)
        lbl_path = label_train_path(ds_dir, basename)
        if not lbl_path.is_file():
            raise MCPToolError(f"Labels not found for '{basename}'", code="labels_missing", status_code=404)
        return lbl_path.read_text(encoding="utf-8", errors="replace")

    @server.resource(
        "hci://overlays/marked/{basename}",
        name="marked_overlay_info",
        description="Metadata and filesystem path for the marked detection preview.",
        mime_type="application/json",
        required_scope="vision:read",
    )
    def read_marked_resource(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        mp = marked_dir(ds_dir) / f"{basename}.jpg"
        return {"basename": basename, "exists": mp.is_file(), "path": str(mp)}

    return server


if __name__ == "__main__":
    create_vision_mcp_server().run_cli()
