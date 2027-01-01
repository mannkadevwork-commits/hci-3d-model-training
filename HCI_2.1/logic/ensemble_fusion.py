#!/usr/bin/env python3
"""
Parallel YOLO-seg + Free AI VLM Consensus & Fusion Engine for HCI_2.1.

Combines:
  - Branch A: Local YOLO-seg polygons (pixel-exact geometry)
  - Branch B: Free AI VLM detections covering all 17 IFC classes + 54 subtypes

Conflict policy (approved):
  - Same class & IoU >= iou_threshold -> `verified_consensus` (Green): keep YOLO polygon + attach VLM subtype/Psets.
  - Different class & IoU >= iou_threshold:
      * If `yolo_conf < yolo_low_conf_threshold` (default 0.25) AND `vlm_conf >= 0.50`:
        AUTO-PREFER VLM label + subtype (`vlm_override`, Amber badge).
      * Else (`yolo_conf >= 0.25`):
        Keep YOLO label & polygon, flag `conflict_review` (Red badge) with both candidates.
  - Unmatched VLM detection (`vlm_conf >= vlm_min_recover_conf`) -> `vlm_recovered` (Amber):
    Convert bbox to clean normalized YOLO-seg polygon (with optional OpenCV contour snapping)
    and pre-fill subtype + IFC Psets.
  - Unmatched YOLO detection -> `yolo_only` (Green if `yolo_conf >= 0.45`, Red low-conf warning if `< 0.25`).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.classes import CLASS_IDS, ID_TO_CLASS
from logic.dataset_io import label_train_path, metadata_dir, resolve_image_for_basename
from logic.ifc_properties import IFC_SCHEMA, get_default_pset, validate_pset
from logic.taxonomy_catalog import normalize_vlm_detection

DEFAULT_IOU_THRESHOLD = 0.35
DEFAULT_YOLO_LOW_CONF = 0.25
DEFAULT_VLM_RECOVER_CONF = 0.55


def _bbox_from_polygon_norm(pts: list[tuple[float, float]]) -> list[float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _polygon_from_bbox_norm(bbox: list[float]) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = bbox
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _polygon_to_yolo_line(class_id: int, pts: list[tuple[float, float]]) -> str:
    coords = " ".join(f"{max(0.0, min(1.0, x)):.6f} {max(0.0, min(1.0, y)):.6f}" for x, y in pts)
    return f"{int(class_id)} {coords}"


def parse_yolo_seg_lines(
    lines: list[str],
    confidences: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Parse normalized YOLO-seg lines into fusion-ready detection dicts."""
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(lines or []):
        parts = raw.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        try:
            cid = int(float(parts[0]))
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if cid not in ID_TO_CLASS:
            continue
        pts = [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
        conf = float(confidences[idx]) if confidences and idx < len(confidences) else 0.50
        out.append(
            {
                "index": idx,
                "class_id": cid,
                "class_name": ID_TO_CLASS[cid],
                "polygon_norm": pts,
                "bbox_xyxy_norm": _bbox_from_polygon_norm(pts),
                "confidence": conf,
            }
        )
    return out


def _snap_bbox_to_contour_if_possible(
    bbox_norm: list[float],
    img_path: Path | None,
    *,
    class_name: str,
) -> list[tuple[float, float]]:
    """
    Convert a VLM bbox into a clean YOLO-seg polygon.
    For structural classes (`Wall`, `Column`, `Slab`), optionally refines against
    strong dark architectural edges inside the ROI when OpenCV is available;
    falls back cleanly to the 4-corner rectangle.
    """
    rect = _polygon_from_bbox_norm(bbox_norm)
    if img_path is None or not img_path.is_file() or class_name not in ("Wall", "Column"):
        return rect
    try:
        import cv2
        import numpy as np

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return rect
        h, w = img.shape[:2]
        x1 = max(0, int(bbox_norm[0] * w))
        y1 = max(0, int(bbox_norm[1] * h))
        x2 = min(w, int(bbox_norm[2] * w))
        y2 = min(h, int(bbox_norm[3] * h))
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            return rect
        roi = img[y1:y2, x1:x2]
        _, mask = cv2.threshold(roi, 180, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return rect
        best = max(cnts, key=cv2.contourArea)
        roi_area = float((x2 - x1) * (y2 - y1))
        if cv2.contourArea(best) < 0.15 * roi_area:
            return rect
        eps = 0.02 * cv2.arcLength(best, True)
        approx = cv2.approxPolyDP(best, eps, True)
        if len(approx) < 3:
            return rect
        pts = [
            ((float(pt[0][0]) + x1) / w, (float(pt[0][1]) + y1) / h)
            for pt in approx
        ]
        return pts
    except Exception:
        return rect


def fuse_detections(
    yolo_detections: list[dict[str, Any]],
    vlm_detections: list[dict[str, Any]],
    *,
    img_path: Path | None = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    yolo_low_conf_threshold: float = DEFAULT_YOLO_LOW_CONF,
    vlm_min_recover_conf: float = DEFAULT_VLM_RECOVER_CONF,
    auto_prefer_vlm_on_low_yolo_conf: bool = True,
) -> dict[str, Any]:
    """
    Fuse YOLO-seg polygons and Free AI VLM detections into a unified 17-class output
    with per-object provenance, confidence tier, and IFC subtype/Pset metadata.
    """
    norm_vlm: list[dict[str, Any]] = []
    for raw in vlm_detections or []:
        if "bbox_xyxy_norm" in raw and "class_id" in raw and "class_name" in raw:
            norm_vlm.append(dict(raw))
        else:
            n = normalize_vlm_detection(raw)
            if n is not None:
                norm_vlm.append(n)

    used_vlm: set[int] = set()
    fused_items: list[dict[str, Any]] = []
    counts_by_status = {
        "verified_consensus": 0,
        "vlm_override": 0,
        "conflict_review": 0,
        "vlm_recovered": 0,
        "yolo_only": 0,
    }

    # 1. Match every YOLO detection against the best overlapping VLM detection
    for ydet in yolo_detections or []:
        best_idx = -1
        best_iou = 0.0
        for vi, vdet in enumerate(norm_vlm):
            if vi in used_vlm:
                continue
            iou = _box_iou(ydet["bbox_xyxy_norm"], vdet["bbox_xyxy_norm"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = vi

        y_cid = int(ydet["class_id"])
        y_cls = ydet["class_name"]
        y_conf = float(ydet.get("confidence", 0.5))
        poly = ydet["polygon_norm"]

        if best_idx >= 0:
            used_vlm.add(best_idx)
            vdet = norm_vlm[best_idx]
            v_cid = int(vdet["class_id"])
            v_cls = vdet["class_name"]
            v_conf = float(vdet.get("confidence", 0.75))

            if y_cid == v_cid:
                # Consensus: crisp YOLO geometry + VLM subtype & Pset enrichment
                status = "verified_consensus"
                badge = "green"
                final_cid, final_cls = y_cid, y_cls
                final_sub = vdet.get("subtype", "")
                final_conf = min(0.99, round(max(y_conf, v_conf) + 0.15, 4))
                needs_review = False
                note = f"YOLO + VLM agreed on {y_cls} (IoU={best_iou:.2f})"
                pset_hints = vdet.get("pset_hints") or {}
            elif auto_prefer_vlm_on_low_yolo_conf and y_conf < yolo_low_conf_threshold and v_conf >= 0.50:
                # Approved Point 2 policy: auto-prefer VLM label when YOLO confidence < 0.25
                status = "vlm_override"
                badge = "amber"
                final_cid, final_cls = v_cid, v_cls
                final_sub = vdet.get("subtype", "")
                final_conf = round(v_conf, 4)
                needs_review = True
                note = (
                    f"Auto-preferred VLM '{v_cls}' (conf={v_conf:.2f}) over low-conf YOLO "
                    f"'{y_cls}' (conf={y_conf:.2f} < {yolo_low_conf_threshold})"
                )
                pset_hints = vdet.get("pset_hints") or {}
            else:
                # Disagreement with confident YOLO -> keep YOLO & flag Red conflict
                status = "conflict_review"
                badge = "red"
                final_cid, final_cls = y_cid, y_cls
                final_sub = ""
                final_conf = round(y_conf, 4)
                needs_review = True
                note = (
                    f"Class conflict (IoU={best_iou:.2f}): YOLO='{y_cls}' ({y_conf:.2f}) "
                    f"vs VLM='{v_cls}' ({v_conf:.2f})"
                )
                pset_hints = {}

            counts_by_status[status] += 1
            fused_items.append(
                {
                    "class_id": final_cid,
                    "class_name": final_cls,
                    "subtype": final_sub,
                    "polygon_norm": poly,
                    "bbox_xyxy_norm": ydet["bbox_xyxy_norm"],
                    "confidence": final_conf,
                    "status": status,
                    "badge": badge,
                    "needs_review": needs_review,
                    "iou": round(best_iou, 4),
                    "yolo_candidate": {"class_id": y_cid, "class_name": y_cls, "confidence": y_conf},
                    "vlm_candidate": {
                        "class_id": v_cid,
                        "class_name": v_cls,
                        "subtype": vdet.get("subtype", ""),
                        "confidence": v_conf,
                    },
                    "pset_hints": pset_hints,
                    "note": note,
                }
            )
        else:
            status = "yolo_only"
            badge = "green" if y_conf >= 0.45 else ("red" if y_conf < yolo_low_conf_threshold else "amber")
            counts_by_status[status] += 1
            fused_items.append(
                {
                    "class_id": y_cid,
                    "class_name": y_cls,
                    "subtype": "",
                    "polygon_norm": poly,
                    "bbox_xyxy_norm": ydet["bbox_xyxy_norm"],
                    "confidence": round(y_conf, 4),
                    "status": status,
                    "badge": badge,
                    "needs_review": y_conf < 0.45,
                    "yolo_candidate": {"class_id": y_cid, "class_name": y_cls, "confidence": y_conf},
                    "vlm_candidate": None,
                    "pset_hints": {},
                    "note": "YOLO-only detection",
                }
            )

    # 2. Recover unmatched VLM detections (especially all 14 non-structural IFC classes + missed Walls/Doors/Windows)
    for vi, vdet in enumerate(norm_vlm):
        if vi in used_vlm:
            continue
        v_conf = float(vdet.get("confidence", 0.75))
        if v_conf < vlm_min_recover_conf:
            continue
        v_cid = int(vdet["class_id"])
        v_cls = vdet["class_name"]
        poly = _snap_bbox_to_contour_if_possible(vdet["bbox_xyxy_norm"], img_path, class_name=v_cls)
        counts_by_status["vlm_recovered"] += 1
        fused_items.append(
            {
                "class_id": v_cid,
                "class_name": v_cls,
                "subtype": vdet.get("subtype", ""),
                "polygon_norm": poly,
                "bbox_xyxy_norm": vdet["bbox_xyxy_norm"],
                "confidence": round(v_conf, 4),
                "status": "vlm_recovered",
                "badge": "amber",
                "needs_review": True,
                "yolo_candidate": None,
                "vlm_candidate": {
                    "class_id": v_cid,
                    "class_name": v_cls,
                    "subtype": vdet.get("subtype", ""),
                    "confidence": v_conf,
                },
                "pset_hints": vdet.get("pset_hints") or {},
                "note": f"Recovered by Free VLM ({v_cls}{(' - ' + vdet['subtype']) if vdet.get('subtype') else ''})",
            }
        )

    # Assign per-class 1-based idx matching Studio UI keys (`{cls_name}_{idx}`)
    class_counters: dict[str, int] = {}
    yolo_lines: list[str] = []
    ifc_props: dict[str, Any] = {}
    for item in fused_items:
        cls_name = item["class_name"]
        class_counters[cls_name] = class_counters.get(cls_name, 0) + 1
        idx = class_counters[cls_name]
        item["idx"] = idx
        item["element_key"] = f"{cls_name}_{idx}"
        yolo_lines.append(_polygon_to_yolo_line(item["class_id"], item["polygon_norm"]))

        # Build validated IFC Pset entry when class exists in IFC_SCHEMA and subtype/hints are present
        if cls_name in IFC_SCHEMA and (item["subtype"] or item["pset_hints"]):
            defaults = get_default_pset(cls_name)
            for pset_name, pset_props in defaults.items():
                for hk, hv in (item["pset_hints"] or {}).items():
                    if hk in IFC_SCHEMA[cls_name]["psets"].get(pset_name, {}):
                        pset_props[hk] = hv
            cleaned = validate_pset(cls_name, defaults)
            ifc_props[item["element_key"]] = {
                "cls_name": cls_name,
                "idx": idx,
                "ifc_class": IFC_SCHEMA[cls_name].get("ifc_class", "IfcBuildingElement"),
                "subtype": item["subtype"],
                "psets": cleaned,
                "material": "",
                "color": "",
                "dimensions": {},
                "source": item["status"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }

    return {
        "ok": True,
        "total_fused": len(fused_items),
        "class_counts": class_counters,
        "status_counts": counts_by_status,
        "needs_review_count": sum(1 for i in fused_items if i["needs_review"]),
        "auto_verified_count": sum(1 for i in fused_items if not i["needs_review"]),
        "yolo_lines": yolo_lines,
        "ifc_props": ifc_props,
        "items": fused_items,
    }


def persist_fused_outputs(
    dataset_dir: str | Path,
    basename: str,
    fusion_result: dict[str, Any],
    *,
    vlm_meta: dict[str, Any] | None = None,
    overwrite_labels: bool = True,
) -> dict[str, Any]:
    """
    Write fused 17-class YOLO-seg labels, IFC Psets, and fusion provenance JSON to disk
    for immediate use in Correct Labels UI, IFC4 export, and Active Learning.
    """
    ds = Path(dataset_dir)
    out_paths: dict[str, str] = {}

    if overwrite_labels and fusion_result.get("yolo_lines"):
        lbl_path = label_train_path(ds, basename)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(fusion_result["yolo_lines"]) + "\n", encoding="utf-8")
        out_paths["label_path"] = str(lbl_path)

    meta_dir = metadata_dir(ds)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Merge into {basename}_ifc_props.json without erasing human-edited keys
    props_path = meta_dir / f"{basename}_ifc_props.json"
    existing_props: dict[str, Any] = {}
    if props_path.is_file():
        try:
            existing_props = json.loads(props_path.read_text(encoding="utf-8"))
        except Exception:
            existing_props = {}
    for k, v in (fusion_result.get("ifc_props") or {}).items():
        existing_props.setdefault(k, v)
    if existing_props:
        props_path.write_text(json.dumps(existing_props, indent=2, ensure_ascii=False), encoding="utf-8")
        out_paths["ifc_props_path"] = str(props_path)

    # Save fusion provenance report for Correct Labels badges
    fusion_path = meta_dir / f"{basename}_fusion.json"
    record = {
        "basename": basename,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "vlm_provider": (vlm_meta or {}).get("provider"),
        "vlm_model": (vlm_meta or {}).get("model"),
        "vlm_cache_hit": (vlm_meta or {}).get("cache_hit", False),
        "total_fused": fusion_result["total_fused"],
        "class_counts": fusion_result["class_counts"],
        "status_counts": fusion_result["status_counts"],
        "needs_review_count": fusion_result["needs_review_count"],
        "auto_verified_count": fusion_result["auto_verified_count"],
        "items": [
            {k: v for k, v in it.items() if k != "polygon_norm"}
            for it in fusion_result.get("items") or []
        ],
    }
    fusion_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    out_paths["fusion_path"] = str(fusion_path)

    return out_paths


def fuse_saved_labels_with_vlm(
    dataset_dir: str | Path,
    basename: str,
    vlm_result: dict[str, Any],
    *,
    yolo_confidences: list[float] | None = None,
    yolo_low_conf_threshold: float = DEFAULT_YOLO_LOW_CONF,
    overwrite_labels: bool = True,
) -> dict[str, Any]:
    """Convenience entrypoint: load saved YOLO labels for `basename`, fuse with `vlm_result`, persist outputs."""
    ds = Path(dataset_dir)
    lbl_path = label_train_path(ds, basename)
    lines = (
        lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if lbl_path.is_file()
        else []
    )
    yolo_dets = parse_yolo_seg_lines(lines, confidences=yolo_confidences)
    img_path = resolve_image_for_basename(ds, basename)
    fused = fuse_detections(
        yolo_dets,
        vlm_result.get("detections") or [],
        img_path=img_path,
        yolo_low_conf_threshold=yolo_low_conf_threshold,
        auto_prefer_vlm_on_low_yolo_conf=True,
    )
    paths = persist_fused_outputs(
        ds,
        basename,
        fused,
        vlm_meta=vlm_result,
        overwrite_labels=overwrite_labels,
    )
    return {
        "ok": True,
        "basename": basename,
        "total_fused": fused["total_fused"],
        "class_counts": fused["class_counts"],
        "status_counts": fused["status_counts"],
        "needs_review_count": fused["needs_review_count"],
        "auto_verified_count": fused["auto_verified_count"],
        "paths": paths,
        "items": fused["items"],
    }
