#!/usr/bin/env python3
"""
Semantic floor-plan analyzer & automated scale estimation for HCI_2.1.

Replaces the no-op stub with:
  1. Dimension-callout scale estimation (when pixel span + architectural text are present)
  2. Statistical door-width prior scale estimation (standard interior door ~0.90 m)
  3. Room text seed classification via logic.room_text_mapper
"""
from __future__ import annotations

import math
from statistics import median
from typing import Any

from config.classes import CLASS_IDS
from logic.room_text_mapper import map_text_annotations

STANDARD_DOOR_WIDTH_M = 0.90
PLAUSIBLE_MPP_MIN = 0.001
PLAUSIBLE_MPP_MAX = 0.10


def estimate_scale_from_dimensions(dimensions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    Compute robust median meters-per-pixel from dimension annotations containing
    both parsed `meters` and measured `span_px` (in pixels).
    """
    ratios: list[float] = []
    used: list[dict[str, Any]] = []
    for d in dimensions or []:
        meters = d.get("meters")
        span_px = d.get("span_px")
        if meters is None or span_px is None:
            continue
        m_val = float(meters)
        px_val = float(span_px)
        if m_val <= 0 or px_val < 5.0:
            continue
        mpp = m_val / px_val
        if PLAUSIBLE_MPP_MIN <= mpp <= PLAUSIBLE_MPP_MAX:
            ratios.append(mpp)
            used.append(d)

    if not ratios:
        return None
    est = float(median(ratios))
    return {
        "meters_per_pixel": round(est, 6),
        "source": "dimension_ocr",
        "confidence": "high" if len(ratios) >= 2 else "medium",
        "samples": len(ratios),
        "evidence": used,
    }


def estimate_scale_from_yolo_doors(
    label_lines: list[str],
    image_w: int,
    image_h: int,
    *,
    nominal_door_m: float = STANDARD_DOOR_WIDTH_M,
) -> dict[str, Any] | None:
    """
    Estimate meters-per-pixel from the median longest bounding-box dimension
    of YOLO Door (class 2) polygons, assuming a standard architectural door width (~0.90m).
    """
    if image_w <= 0 or image_h <= 0:
        return None
    door_cid = CLASS_IDS["Door"]
    spans_px: list[float] = []

    for line in label_lines or []:
        parts = line.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            continue
        if cid != door_cid:
            continue
        coords = [float(x) for x in parts[1:]]
        xs = [coords[i] * image_w for i in range(0, len(coords), 2)]
        ys = [coords[i + 1] * image_h for i in range(0, len(coords), 2)]
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        span = max(dx, dy)
        if span >= 8.0 and math.isfinite(span):
            spans_px.append(span)

    if not spans_px:
        return None

    med_px = float(median(spans_px))
    mpp = float(nominal_door_m) / med_px
    if not (PLAUSIBLE_MPP_MIN <= mpp <= PLAUSIBLE_MPP_MAX):
        return None

    return {
        "meters_per_pixel": round(mpp, 6),
        "source": "door_prior",
        "confidence": "medium",
        "samples": len(spans_px),
        "median_door_px": round(med_px, 2),
        "nominal_door_m": nominal_door_m,
    }


def extract_text_seeds(img: Any, annotations: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Return normalized text seeds from supplied VLM/OCR annotations."""
    return list(annotations or [])


def analyse_floor_plan(
    img: Any,
    labelled_or_heur: dict[str, Any] | None,
    *,
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Backward-compatible floor-plan semantic analyzer called by _autolabel_worker
    and hci-semantic-mcp.
    """
    enhanced = dict(labelled_or_heur) if labelled_or_heur else {}
    seeds = extract_text_seeds(img, annotations=annotations)
    mapped = map_text_annotations(seeds)
    room_map = {r["id"]: r for r in mapped["rooms"]}

    enhanced["_room_names"] = room_map
    enhanced["_ocr_seeds"] = seeds
    enhanced["_dimensions"] = mapped["dimensions"]
    enhanced["_analyzer_used"] = bool(seeds)
    return enhanced


def draw_analysis_overlay(img: Any, analysis_data: dict[str, Any]) -> Any:
    return img
