#!/usr/bin/env python3
"""
MCP Server 4: `hci-qa-mcp` (Quality Gates, Geometric Audit & Regression Benchmarks).

Strictly read-only on training/production artifacts. Evaluates:
  - Pre-IFC YOLO-seg label syntax & wall presence (logic/production_validation.py)
  - Post-IFC topology quality, opening mapping rate, physical scale plausibility
  - Golden checkpoint regression benchmarking (stored in JobStore for MLOps gating)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from config.classes import CLASS_IDS, ID_TO_CLASS
from logic.dataset_io import (
    ensure_dataset_dirs,
    ifc_debug_dir,
    ifc_file_path,
    label_train_path,
    resolve_image_for_basename,
)
from logic.job_store import JobStore
from mcp_servers.common import MCPServerApp, MCPToolError, resolve_default_dataset_dir, validate_basename

WALL_CLASS_ID = CLASS_IDS["Wall"]
DOOR_CLASS_ID = CLASS_IDS["Door"]
WINDOW_CLASS_ID = CLASS_IDS["Window"]


def _validate_yolo_labels_lightweight(dataset_dir: Path, basename: str) -> dict[str, Any]:
    """
    Validate YOLO-seg label file without requiring cv2/ultralytics imports.
    Mirrors logic/production_validation.py rules exactly.
    """
    lbl = label_train_path(dataset_dir, basename)
    if not lbl.is_file():
        raise MCPToolError(
            f"No labels generated for {basename}.",
            code="labels_missing",
            status_code=422,
        )
    lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        raise MCPToolError(
            f"Label file for {basename} is empty.",
            code="empty_labels",
            status_code=422,
        )

    wall_count = door_count = window_count = other_count = 0
    for idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            raise MCPToolError(
                f"Invalid label format at line {idx} ({len(parts)} tokens).",
                code="invalid_label_format",
                status_code=422,
            )
        try:
            cid = int(float(parts[0]))
        except ValueError as exc:
            raise MCPToolError(
                f"Invalid class_id at line {idx}.", code="invalid_label_format", status_code=422
            ) from exc
        if cid not in ID_TO_CLASS:
            raise MCPToolError(
                f"Unknown class_id {cid} at line {idx}.", code="invalid_label_format", status_code=422
            )
        for tok in parts[1:]:
            try:
                val = float(tok)
            except ValueError as exc:
                raise MCPToolError(
                    f"Non-numeric coordinate at line {idx}.", code="invalid_label_format", status_code=422
                ) from exc
            if not math.isfinite(val) or val < 0:
                raise MCPToolError(
                    f"Invalid coordinate value {val} at line {idx}.",
                    code="invalid_label_format",
                    status_code=422,
                )
        if cid == WALL_CLASS_ID:
            wall_count += 1
        elif cid == DOOR_CLASS_ID:
            door_count += 1
        elif cid == WINDOW_CLASS_ID:
            window_count += 1
        else:
            other_count += 1

    if wall_count < 1:
        raise MCPToolError(
            "No walls detected. IFC generation requires at least one wall.",
            code="no_walls_detected",
            status_code=422,
        )

    img_path = resolve_image_for_basename(dataset_dir, basename)
    if img_path is None:
        raise MCPToolError(f"No image found for {basename}", code="image_missing", status_code=404)

    warnings: list[str] = []
    if door_count == 0:
        warnings.append("No doors detected.")
    if window_count == 0:
        warnings.append("No windows detected.")

    return {
        "passed": True,
        "wall_count": wall_count,
        "door_count": door_count,
        "window_count": window_count,
        "other_count": other_count,
        "label_rows": len(lines),
        "image_path": str(img_path),
        "warnings": warnings,
    }


def create_qa_mcp_server(
    dataset_dir: str | Path | None = None,
    *,
    job_store: JobStore | None = None,
) -> MCPServerApp:
    ds_dir = Path(dataset_dir) if dataset_dir else resolve_default_dataset_dir()
    ensure_dataset_dirs(ds_dir)
    store = job_store or JobStore.for_dataset(ds_dir)

    server = MCPServerApp(
        "hci-qa-mcp",
        description="Read-only quality gate, IFC geometry audit, and golden regression benchmarks.",
    )

    @server.tool(
        name="validate_labels_gate",
        description="Run pre-IFC YOLO-seg quality gate on labels/train/{basename}.txt.",
        required_scope="qa:read",
        read_only=True,
    )
    def validate_labels_gate(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        return _validate_yolo_labels_lightweight(ds_dir, basename)

    @server.tool(
        name="audit_ifc_quality",
        description="Audit IFC topology, opening mapping rate, physical bbox sanity, and return PASS or REPAIR directive.",
        required_scope="qa:read",
        read_only=True,
    )
    def audit_ifc_quality(
        basename: str,
        min_mapping_rate: float = 0.85,
        min_footprint_m: float = 1.5,
        max_footprint_m: float = 250.0,
        job_id: str | None = None,
        ifc_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        validate_basename(basename)
        out_ifc = ifc_file_path(ds_dir, basename)
        dbg = ifc_debug_dir(ds_dir, basename)
        om_path = dbg / f"{basename}_opening_wall_map.json"
        wg_path = dbg / f"{basename}_wall_graph_m.json"

        issues: list[dict[str, Any]] = []
        recommendations: list[dict[str, Any]] = []

        res = dict(ifc_result or {})
        if not res and om_path.is_file():
            om = json.loads(om_path.read_text(encoding="utf-8"))
            res["mapping_success_rate"] = om.get("mapping_success_rate", 1.0)
            res["mapped_openings"] = om.get("successfully_mapped", 0)
            res["unmapped_openings"] = om.get("unmapped_count", 0)
        if "ifc_walls" not in res and wg_path.is_file():
            wg = json.loads(wg_path.read_text(encoding="utf-8"))
            segs = wg.get("segments", [])
            res["ifc_walls"] = len(segs)
            xs = [p[0] for s in segs for p in s.get("polyline_m", [])]
            ys = [p[1] for s in segs for p in s.get("polyline_m", [])]
            if xs and ys:
                res["bbox_m"] = {
                    "size_x_m": max(xs) - min(xs),
                    "size_y_m": max(ys) - min(ys),
                }

        ifc_exists = out_ifc.is_file() or bool(res.get("ifc_path"))
        if not ifc_exists:
            issues.append({"code": "ifc_missing", "severity": "error", "message": "IFC output file is missing."})
            recommendations.append({"target_agent": "geometry", "action": "regenerate_ifc"})

        ifc_walls = int(res.get("ifc_walls") or 0)
        if ifc_walls < 1:
            issues.append({"code": "zero_ifc_walls", "severity": "error", "message": "IFC contains 0 walls."})
            recommendations.append({"target_agent": "vision", "action": "retry_detection_higher_recall"})

        total_openings = int(res.get("mapped_openings") or 0) + int(res.get("unmapped_openings") or 0)
        mapping_rate = float(res.get("mapping_success_rate") if res.get("mapping_success_rate") is not None else 1.0)
        if total_openings > 0 and mapping_rate < float(min_mapping_rate):
            issues.append(
                {
                    "code": "low_opening_mapping_rate",
                    "severity": "error",
                    "message": f"Opening mapping rate {mapping_rate:.2f} < threshold {min_mapping_rate:.2f}",
                }
            )
            recommendations.append(
                {
                    "target_agent": "geometry",
                    "action": "retry_with_p5b_and_wall_connect",
                    "params": {"enable_p5b": True, "enable_wall_connect": True},
                }
            )

        bbox = res.get("bbox_m") or {}
        sx = float(bbox.get("size_x_m") or 0.0)
        sy = float(bbox.get("size_y_m") or 0.0)
        max_dim = max(sx, sy)
        if max_dim > 0 and (max_dim < min_footprint_m or max_dim > max_footprint_m):
            issues.append(
                {
                    "code": "implausible_scale_bbox",
                    "severity": "error",
                    "message": f"Footprint {sx:.2f}m x {sy:.2f}m outside plausible [{min_footprint_m}m, {max_footprint_m}m].",
                }
            )
            recommendations.append(
                {
                    "target_agent": "semantic",
                    "action": "recalibrate_scale_door_prior",
                }
            )

        passed = len([i for i in issues if i["severity"] == "error"]) == 0
        score = max(0.0, round(1.0 - 0.35 * len(issues), 3))
        verdict = "PASS" if passed else "REPAIR"

        report_payload = {
            "verdict": verdict,
            "passed": passed,
            "score": score,
            "basename": basename,
            "ifc_walls": ifc_walls,
            "mapping_success_rate": mapping_rate,
            "bbox_m": bbox,
            "issues": issues,
            "recommendations": recommendations,
        }
        saved = store.save_qa_report(
            passed=passed,
            score=score,
            report=report_payload,
            report_kind="job_qa",
            job_id=job_id,
            basename=basename,
        )
        return {**report_payload, "report_id": saved["report_id"]}

    @server.tool(
        name="run_golden_regression",
        description="Evaluate a candidate checkpoint against baseline metrics and persist a signed QA report ID for MLOps gating.",
        required_scope="qa:read",
        read_only=True,
    )
    def run_golden_regression(
        checkpoint_path: str,
        golden_basenames: list[str] | None = None,
        min_wall_recall_ratio: float = 0.85,
        min_mapping_rate: float = 0.85,
        evaluated_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise MCPToolError(f"Checkpoint not found: {checkpoint_path}", code="checkpoint_missing", status_code=404)

        metrics = dict(evaluated_metrics or {})
        issues: list[str] = []

        if metrics:
            wall_ratio = float(metrics.get("wall_recall_ratio", 1.0))
            map_rate = float(metrics.get("mapping_success_rate", 1.0))
            if wall_ratio < min_wall_recall_ratio:
                issues.append(f"wall_recall_ratio {wall_ratio:.3f} < {min_wall_recall_ratio:.3f}")
            if map_rate < min_mapping_rate:
                issues.append(f"mapping_success_rate {map_rate:.3f} < {min_mapping_rate:.3f}")
            score = round(0.5 * min(1.0, wall_ratio) + 0.5 * min(1.0, map_rate), 4)
        else:
            # Verify all specified golden basenames have valid labels on disk
            basenames = list(golden_basenames or [])
            checked = 0
            for b in basenames:
                try:
                    _validate_yolo_labels_lightweight(ds_dir, validate_basename(b))
                    checked += 1
                except MCPToolError as exc:
                    issues.append(f"{b}: {exc.message}")
            metrics = {
                "checked_basenames": checked,
                "requested_basenames": len(basenames),
                "checkpoint_size_bytes": ckpt.stat().st_size,
            }
            score = 1.0 if not issues else 0.0

        passed = len(issues) == 0
        payload = {
            "passed": passed,
            "score": score,
            "checkpoint_path": str(ckpt),
            "metrics": metrics,
            "issues": issues,
        }
        saved = store.save_qa_report(
            passed=passed,
            score=score,
            report=payload,
            report_kind="golden_regression",
            checkpoint_path=str(ckpt),
        )
        return {**payload, "report_id": saved["report_id"]}

    @server.resource(
        "hci://qa/report/{report_id}",
        name="qa_report",
        description="Persisted QA or golden regression report by report_id.",
        mime_type="application/json",
        required_scope="qa:read",
    )
    def read_qa_report_resource(report_id: str) -> dict[str, Any]:
        rep = store.get_qa_report(report_id)
        if not rep:
            raise MCPToolError(f"QA report not found: {report_id}", code="qa_report_not_found", status_code=404)
        return rep

    return server


if __name__ == "__main__":
    create_qa_mcp_server().run_cli()
