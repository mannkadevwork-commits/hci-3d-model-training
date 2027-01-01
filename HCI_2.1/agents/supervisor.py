#!/usr/bin/env python3
"""
Agent 1: Supervisor / Pipeline Orchestrator Agent.

Coordinates Vision -> Semantic/Scale -> Label QA Gate -> Geometry/IFC4 ->
Post-IFC QA Critic with an automated self-healing repair loop (up to max_retries),
durable SQLite state transitions, and bounded async execution.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agents.geometry_agent import GeometryBimAgent
from agents.mlops_agent import MlopsActiveLearningAgent
from agents.qa_agent import QaCriticAgent
from agents.semantic_agent import SemanticScaleAgent
from agents.vision_agent import VisionAgent
from logic.job_store import JobStore
from mcp_servers.common import MCPToolError
from mcp_servers.geometry_ifc_server import create_geometry_ifc_mcp_server
from mcp_servers.mlops_server import create_mlops_mcp_server
from mcp_servers.qa_server import create_qa_mcp_server
from mcp_servers.semantic_server import create_semantic_mcp_server
from mcp_servers.vision_server import create_vision_mcp_server


def _ms_since(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


class PipelineSupervisor:
    """Multi-agent orchestrator coordinating all 5 HCI_2.1 domain MCP servers."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        job_store: JobStore | None = None,
        vision_agent: VisionAgent | None = None,
        semantic_agent: SemanticScaleAgent | None = None,
        geometry_agent: GeometryBimAgent | None = None,
        qa_agent: QaCriticAgent | None = None,
        mlops_agent: MlopsActiveLearningAgent | None = None,
        max_workers: int = 2,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.store = job_store or JobStore.for_dataset(self.dataset_dir)

        self.vision_mcp = create_vision_mcp_server(self.dataset_dir)
        self.semantic_mcp = create_semantic_mcp_server(self.dataset_dir)
        self.geometry_mcp = create_geometry_ifc_mcp_server(self.dataset_dir)
        self.qa_mcp = create_qa_mcp_server(self.dataset_dir, job_store=self.store)
        self.mlops_mcp = create_mlops_mcp_server(self.dataset_dir, job_store=self.store)

        self.vision = vision_agent or VisionAgent(self.vision_mcp)
        self.semantic = semantic_agent or SemanticScaleAgent(self.semantic_mcp)
        self.geometry = geometry_agent or GeometryBimAgent(self.geometry_mcp)
        self.qa = qa_agent or QaCriticAgent(self.qa_mcp)
        self.mlops = mlops_agent or MlopsActiveLearningAgent(self.mlops_mcp, self.qa)
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="hci21-agent")

    def submit_job(
        self,
        *,
        filename: str,
        image_bytes: bytes,
        meters_per_pixel: float | None = None,
        annotations: list[dict[str, Any]] | None = None,
        max_retries: int = 2,
        skip_vision_if_labels_exist: bool = False,
        enable_parallel_vlm: bool = True,
        vlm_provider: str | None = None,
        vlm_mock_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Enqueue an asynchronous floorplan->IFC4 multi-agent job and return immediately."""
        job = self.store.create_job(
            original_filename=filename,
            meters_per_pixel=meters_per_pixel,
            max_retries=max_retries,
        )
        self._executor.submit(
            self._execute_job,
            job["job_id"],
            filename,
            image_bytes,
            meters_per_pixel,
            annotations,
            skip_vision_if_labels_exist,
            enable_parallel_vlm,
            vlm_provider,
            vlm_mock_payload,
        )
        return job

    def run_sync(
        self,
        *,
        filename: str,
        image_bytes: bytes,
        meters_per_pixel: float | None = None,
        annotations: list[dict[str, Any]] | None = None,
        max_retries: int = 2,
        skip_vision_if_labels_exist: bool = False,
        enable_parallel_vlm: bool = True,
        vlm_provider: str | None = None,
        vlm_mock_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the full multi-agent pipeline synchronously and return the final job record."""
        job = self.store.create_job(
            original_filename=filename,
            meters_per_pixel=meters_per_pixel,
            max_retries=max_retries,
        )
        return self._execute_job(
            job["job_id"],
            filename,
            image_bytes,
            meters_per_pixel,
            annotations,
            skip_vision_if_labels_exist,
            enable_parallel_vlm,
            vlm_provider,
            vlm_mock_payload,
        )

    def _transition(
        self,
        job_id: str,
        state: str,
        message: str,
        payload: dict[str, Any] | None = None,
        **updates: Any,
    ) -> dict[str, Any]:
        job = self.store.update_job(job_id, state=state, **updates)
        self.store.append_event(job_id, "state_change", state, message, payload or {})
        return job

    def _execute_job(
        self,
        job_id: str,
        filename: str,
        image_bytes: bytes,
        meters_per_pixel: float | None,
        annotations: list[dict[str, Any]] | None,
        skip_vision_if_labels_exist: bool,
        enable_parallel_vlm: bool = True,
        vlm_provider: str | None = None,
        vlm_mock_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        timings: dict[str, int] = {
            "ingest_ms": 0,
            "vision_ms": 0,
            "fusion_ms": 0,
            "semantic_ms": 0,
            "validation_ms": 0,
            "geometry_ms": 0,
            "qa_ms": 0,
            "total_ms": 0,
        }
        warnings: list[str] = []
        job = self.store.get_job(job_id) or {}
        max_retries = int(job.get("max_retries", 2))

        try:
            # 1. Ingest
            t_in = time.perf_counter()
            ing = self.vision.ingest(filename, image_bytes, unique=not skip_vision_if_labels_exist)
            timings["ingest_ms"] = _ms_since(t_in)
            basename = ing["basename"]
            self._transition(
                job_id,
                "INGESTED",
                f"Ingested {ing['stored_filename']}",
                {"basename": basename},
                basename=basename,
                stored_filename=ing["stored_filename"],
                stage_timings=timings,
            )

            # 2. Parallel Vision Detection (Branch A: YOLO) + Free AI VLM (Branch B: 17-class VLM)
            image_wh: list[int] | None = None
            vlm_res: dict[str, Any] | None = None
            fusion_summary: dict[str, Any] | None = None
            t_vis = time.perf_counter()
            self._transition(
                job_id,
                "DETECTING",
                f"Running parallel YOLO + Free AI VLM analysis for {basename}",
                {"parallel_vlm": enable_parallel_vlm},
            )
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="hci21-par") as par_pool:
                fut_vis = (
                    par_pool.submit(self.vision.detect, basename, attempt=0)
                    if not skip_vision_if_labels_exist
                    else None
                )
                fut_vlm = (
                    par_pool.submit(
                        self.semantic.analyze_vlm,
                        basename,
                        provider=vlm_provider,
                        mock_payload=vlm_mock_payload,
                    )
                    if enable_parallel_vlm
                    else None
                )
                if fut_vis is not None:
                    vis_res = fut_vis.result()
                    image_wh = vis_res.get("image_wh")
                    if vis_res.get("warning"):
                        warnings.append(str(vis_res["warning"]))
                if fut_vlm is not None:
                    try:
                        vlm_res = fut_vlm.result()
                    except Exception as exc:
                        warnings.append(f"Parallel VLM check skipped: {exc}")
                        vlm_res = None
            timings["vision_ms"] = _ms_since(t_vis)

            # 2b. Consensus Fusion (merge YOLO geometry + Free VLM 17 classes/subtypes)
            merged_annotations = list(annotations or [])
            if vlm_res and vlm_res.get("ok") and (vlm_res.get("detections") or []):
                t_fus = time.perf_counter()
                fusion_summary = self.semantic.fuse_with_yolo(
                    basename,
                    vlm_result=vlm_res,
                    overwrite_labels=True,
                )
                timings["fusion_ms"] = _ms_since(t_fus)
                self.store.append_event(
                    job_id,
                    "fusion_complete",
                    "DETECTING",
                    f"Fused YOLO + {vlm_res.get('provider')} ({fusion_summary.get('total_fused')} items)",
                    {
                        "status_counts": fusion_summary.get("status_counts"),
                        "class_counts": fusion_summary.get("class_counts"),
                        "needs_review_count": fusion_summary.get("needs_review_count"),
                    },
                )
                # Feed VLM-discovered room texts and scale clues into semantic calibration
                for rt in vlm_res.get("room_texts") or []:
                    if isinstance(rt, dict) and rt.get("text"):
                        merged_annotations.append(rt)
                for sc in vlm_res.get("scale_clues") or []:
                    if isinstance(sc, dict) and sc.get("text"):
                        merged_annotations.append(sc)

            # 3. Pre-IFC Label Gate (QA Critic Agent)
            t_val = time.perf_counter()
            val_res = self.qa.validate_labels(basename)
            timings["validation_ms"] = _ms_since(t_val)
            warnings.extend(val_res.get("warnings") or [])

            # 4. Semantic & Scale Calibration Agent
            t_sem = time.perf_counter()
            self._transition(job_id, "CALIBRATING", f"Inferring scale and semantic metadata for {basename}")
            sem_res = self.semantic.enrich_and_calibrate(
                basename,
                explicit_mpp=meters_per_pixel,
                annotations=merged_annotations or None,
                image_wh=image_wh,
            )
            timings["semantic_ms"] = _ms_since(t_sem)
            resolved_mpp = float(sem_res["scale"]["meters_per_pixel"])

            # 5. Geometry/IFC4 + Post-IFC QA Self-Healing Loop
            attempt = 0
            enable_p5b = True
            enable_wall_connect = True
            ifc_res: dict[str, Any] = {}
            qa_res: dict[str, Any] = {}

            while True:
                t_geo = time.perf_counter()
                self._transition(
                    job_id,
                    "BUILDING_IFC" if attempt == 0 else "REPAIRING",
                    f"Generating IFC4 (attempt {attempt + 1}/{max_retries + 1})",
                    {"attempt": attempt, "enable_p5b": enable_p5b, "enable_wall_connect": enable_wall_connect},
                    retry_count=attempt,
                    meters_per_pixel=resolved_mpp,
                )
                ifc_res = self.geometry.build_ifc(
                    basename,
                    meters_per_pixel=resolved_mpp,
                    enable_p5b=enable_p5b,
                    enable_wall_connect=enable_wall_connect,
                    attach_psets=True,
                    include_spaces=True,
                )
                timings["geometry_ms"] += _ms_since(t_geo)

                t_qa = time.perf_counter()
                self._transition(job_id, "VERIFYING", f"Auditing IFC4 quality (attempt {attempt + 1})")
                qa_res = self.qa.audit_ifc(basename, job_id=job_id, ifc_result=ifc_res)
                timings["qa_ms"] += _ms_since(t_qa)

                if qa_res.get("verdict") == "PASS":
                    timings["total_ms"] = _ms_since(t0)
                    return self._transition(
                        job_id,
                        "COMPLETED",
                        "IFC4 generated and passed QA audit",
                        {"score": qa_res.get("score"), "download_url": ifc_res.get("download_url")},
                        download_url=ifc_res.get("download_url", f"/api/ifc/file/{basename}"),
                        qa_report=qa_res,
                        result=ifc_res,
                        warnings=warnings,
                        stage_timings=timings,
                        retry_count=attempt,
                    )

                if attempt >= max_retries:
                    timings["total_ms"] = _ms_since(t0)
                    warnings.append("QA audit did not pass after max retries; escalated to NEEDS_HUMAN.")
                    return self._transition(
                        job_id,
                        "NEEDS_HUMAN",
                        "Escalated to Studio UI after max QA repair retries",
                        {"issues": qa_res.get("issues", [])},
                        download_url=ifc_res.get("download_url", f"/api/ifc/file/{basename}"),
                        qa_report=qa_res,
                        result=ifc_res,
                        warnings=warnings,
                        stage_timings=timings,
                        retry_count=attempt,
                    )

                # Apply QA Critic repair directive before next attempt
                attempt += 1
                recs = qa_res.get("recommendations") or []
                for rec in recs:
                    target = rec.get("target_agent")
                    if target == "vision" and not skip_vision_if_labels_exist:
                        t_vr = time.perf_counter()
                        self.vision.detect(basename, attempt=attempt)
                        timings["vision_ms"] += _ms_since(t_vr)
                    elif target == "semantic":
                        t_sr = time.perf_counter()
                        sem_retry = self.semantic.enrich_and_calibrate(
                            basename,
                            explicit_mpp=None,
                            annotations=None,
                            image_wh=image_wh,
                            force_door_prior=True,
                        )
                        resolved_mpp = float(sem_retry["scale"]["meters_per_pixel"])
                        timings["semantic_ms"] += _ms_since(t_sr)
                    elif target == "geometry":
                        params = rec.get("params") or {}
                        enable_p5b = bool(params.get("enable_p5b", True))
                        enable_wall_connect = bool(params.get("enable_wall_connect", True))

        except MCPToolError as exc:
            timings["total_ms"] = _ms_since(t0)
            return self._transition(
                job_id,
                "FAILED",
                exc.message,
                {"error_code": exc.code},
                error_code=exc.code,
                error_message=exc.message,
                warnings=warnings,
                stage_timings=timings,
            )
        except Exception as exc:
            timings["total_ms"] = _ms_since(t0)
            return self._transition(
                job_id,
                "FAILED",
                f"Unexpected pipeline error: {exc}",
                {"error_code": "internal_error"},
                error_code="internal_error",
                error_message=str(exc),
                warnings=warnings,
                stage_timings=timings,
            )
