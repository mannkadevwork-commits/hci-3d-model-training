#!/usr/bin/env python3
"""
MCP Server 5: `hci-mlops-mcp` (Active Learning, Dataset Import & Safe Promotion).

Wraps:
  - logic/cubicasa_dataset_import.py
  - logic/training_service.py
  - logic/model_registry.py
  - logic/job_store.py

SAFETY INVARIANT:
  `promote_to_hci21_active` strictly enforces:
    1. Mandatory passing QA golden regression report (`qa_report_id`).
    2. Permanent refusal to touch `best_gdrive.pt`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from logic.dataset_io import ensure_dataset_dirs
from logic.job_store import JobStore
from logic.model_registry import (
    HCI21_ACTIVE_MODEL_PATH,
    PRODUCTION_MODEL_PATH,
    ProductionModelProtectedError,
    PromotionGateError,
    list_candidate_checkpoints,
    promote_hci21_checkpoint,
)
from logic.training_service import (
    TrainingBusyError,
    get_training_coordinator,
    run_finetune_job,
    swa_merge_checkpoints,
)
from mcp_servers.common import MCPServerApp, MCPToolError, resolve_default_dataset_dir, validate_basename


def create_mlops_mcp_server(
    dataset_dir: str | Path | None = None,
    *,
    job_store: JobStore | None = None,
    active_model_path: str | Path | None = None,
    production_model_path: str | Path | None = None,
) -> MCPServerApp:
    ds_dir = Path(dataset_dir) if dataset_dir else resolve_default_dataset_dir()
    ensure_dataset_dirs(ds_dir)
    store = job_store or JobStore.for_dataset(ds_dir)
    active_pt = Path(active_model_path) if active_model_path else HCI21_ACTIVE_MODEL_PATH
    prod_pt = Path(production_model_path) if production_model_path else PRODUCTION_MODEL_PATH

    server = MCPServerApp(
        "hci-mlops-mcp",
        description="CubiCasa dataset import, active-learning correction queue, fine-tuning, SWA merge, and QA-gated HCI_2.1 model promotion.",
    )

    @server.tool(
        name="record_human_correction",
        description="Record a human-in-the-loop corrected floor-plan basename in the durable correction ledger.",
        required_scope="mlops:write",
    )
    def record_human_correction(
        basename: str,
        operator: str = "studio_ui",
        action: str = "edit",
    ) -> dict[str, Any]:
        validate_basename(basename)
        entry = store.record_correction(basename, operator=operator, action=action)
        return {"ok": True, "entry": entry}

    @server.tool(
        name="list_correction_queue",
        description="List human-corrected basenames waiting for active-learning fine-tuning.",
        required_scope="mlops:read",
        read_only=True,
    )
    def list_correction_queue(unconsumed_only: bool = True) -> dict[str, Any]:
        items = store.list_corrections(unconsumed_only=unconsumed_only)
        return {
            "ok": True,
            "count": len(items),
            "basenames": [i["basename"] for i in items],
            "items": items,
        }

    @server.tool(
        name="import_cubicasa_dataset",
        description="Validate (SHA-256 + 17-class taxonomy) and import a frozen CubiCasa YOLO-seg dataset.",
        required_scope="mlops:train",
    )
    def import_cubicasa_dataset_tool(
        source_dir: str,
        version_id: str | None = None,
    ) -> dict[str, Any]:
        from logic.cubicasa_dataset_import import CubicasaImportError, import_cubicasa_dataset

        try:
            res = import_cubicasa_dataset(source_dir, ds_dir, version_id=version_id)
            return {"ok": True, "import_result": res.to_dict()}
        except CubicasaImportError as exc:
            raise MCPToolError(str(exc), code="cubicasa_import_failed", status_code=422) from exc

    @server.tool(
        name="submit_finetune_job",
        description="Run isolated YOLO-seg fine-tuning on corrected or selected basenames and return candidate checkpoint.",
        required_scope="mlops:train",
    )
    def submit_finetune_job(
        base_model: str,
        scope: str = "corrected",
        basenames: list[str] | None = None,
        epochs: int = 5,
        batch: int = 2,
        imgsz: int = 640,
        run_name: str | None = None,
    ) -> dict[str, Any]:
        selected: list[str] | None = None
        if basenames:
            selected = [validate_basename(b) for b in basenames]
        elif scope == "corrected":
            selected = [i["basename"] for i in store.list_corrections(unconsumed_only=True)]
            if not selected:
                raise MCPToolError(
                    "Correction queue is empty. Record corrections or use scope='all'.",
                    code="empty_correction_queue",
                    status_code=400,
                )

        try:
            res = run_finetune_job(
                ds_dir,
                base_model=base_model,
                selected_basenames=selected,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                run_name=run_name,
            )
        except TrainingBusyError as exc:
            raise MCPToolError(str(exc), code="training_busy", status_code=409) from exc
        except Exception as exc:
            raise MCPToolError(f"Fine-tune failed: {exc}", code="training_failed", status_code=500) from exc

        if res.get("ok") and res.get("trained_basenames"):
            store.mark_corrections_consumed(res["trained_basenames"], res["run_name"])
        return res

    @server.tool(
        name="merge_models_swa",
        description="Weight-average two YOLO checkpoints (alpha*A + (1-alpha)*B) into a new candidate checkpoint.",
        required_scope="mlops:train",
    )
    def merge_models_swa(
        model_a: str,
        model_b: str,
        alpha: float = 0.5,
        name: str = "merged",
    ) -> dict[str, Any]:
        try:
            return swa_merge_checkpoints(
                model_a,
                model_b,
                output_dir=ds_dir / "runs",
                alpha=alpha,
                name=name,
            )
        except Exception as exc:
            raise MCPToolError(f"SWA merge failed: {exc}", code="merge_failed", status_code=400) from exc

    @server.tool(
        name="promote_to_hci21_active",
        description="Promote a QA-verified checkpoint to best_hci21.pt. Requires passing qa_report_id; permanently blocks best_gdrive.pt.",
        required_scope="mlops:promote",
    )
    def promote_to_hci21_active(
        candidate_checkpoint: str,
        qa_report_id: str,
        source: str = "mlops_agent",
        requested_dest: str | None = None,
    ) -> dict[str, Any]:
        try:
            return promote_hci21_checkpoint(
                candidate_checkpoint,
                source=source,
                active_model_path=active_pt,
                production_model_path=prod_pt,
                requested_dest=requested_dest,
                require_qa_gate=True,
                qa_report_id=qa_report_id,
                job_store=store,
            )
        except ProductionModelProtectedError as exc:
            raise MCPToolError(str(exc), code="production_model_protected", status_code=403) from exc
        except PromotionGateError as exc:
            raise MCPToolError(str(exc), code="promotion_gate_failed", status_code=412) from exc
        except FileNotFoundError as exc:
            raise MCPToolError(str(exc), code="checkpoint_missing", status_code=404) from exc

    @server.tool(
        name="get_training_status",
        description="Inspect active GPU training lock status and recent model promotions.",
        required_scope="mlops:read",
        read_only=True,
    )
    def get_training_status() -> dict[str, Any]:
        coord = get_training_coordinator()
        return {
            "ok": True,
            "training_busy": coord.is_busy,
            "active_job": coord.active_job,
            "unconsumed_corrections": len(store.list_corrections(unconsumed_only=True)),
            "recent_promotions": store.list_model_promotions(limit=10),
        }

    @server.resource(
        "hci://models/versions",
        name="model_versions",
        description="Available checkpoints and promotion audit log (best_gdrive.pt marked read-only).",
        mime_type="application/json",
        required_scope="mlops:read",
    )
    def read_model_versions_resource() -> dict[str, Any]:
        return {
            "candidates": list_candidate_checkpoints(ds_dir, project_root=active_pt.parent),
            "promotions": store.list_model_promotions(limit=25),
        }

    @server.resource(
        "hci://training/corrected_queue",
        name="corrected_queue",
        description="Unconsumed human-corrected basenames queued for fine-tuning.",
        mime_type="application/json",
        required_scope="mlops:read",
    )
    def read_corrected_queue_resource() -> dict[str, Any]:
        return list_correction_queue(unconsumed_only=True)

    return server


if __name__ == "__main__":
    create_mlops_mcp_server().run_cli()
