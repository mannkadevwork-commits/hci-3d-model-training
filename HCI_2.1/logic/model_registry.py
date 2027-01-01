#!/usr/bin/env python3
"""
Model registry and production-protection policy for HCI_2.1.

Enforces the invariant that HCI_2.1 may ONLY promote checkpoints to
`best_hci21.pt` and must NEVER write or overwrite `best_gdrive.pt`.
Also supports mandatory QA regression gating for autonomous MLOps promotions.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

from logic.job_store import JobStore

HCI_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = HCI_DIR.parent

PRODUCTION_MODEL_PATH = PROJECT_ROOT / "best_gdrive.pt"
HCI21_ACTIVE_MODEL_PATH = PROJECT_ROOT / "best_hci21.pt"


class ProductionModelProtectedError(RuntimeError):
    """Raised whenever an operation attempts to modify best_gdrive.pt."""


class PromotionGateError(ValueError):
    """Raised when an autonomous promotion lacks a passing QA benchmark gate."""


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_production_model_path(
    path: str | Path,
    *,
    production_model_path: str | Path | None = None,
) -> bool:
    """Return True if `path` resolves to the protected production weights file."""
    prod = Path(production_model_path or PRODUCTION_MODEL_PATH)
    try:
        if Path(path).resolve() == prod.resolve():
            return True
    except Exception:
        pass
    norm_a = os.path.normcase(os.path.abspath(str(path)))
    norm_b = os.path.normcase(os.path.abspath(str(prod)))
    if norm_a == norm_b:
        return True
    # Extra defense-in-depth: never allow targeting any file literally named best_gdrive.pt
    return Path(path).name.lower() == "best_gdrive.pt"


def _invalidate_yolo_cache_safe() -> None:
    try:
        from logic.yolo_inference import invalidate_model_cache

        invalidate_model_cache()
    except Exception:
        # Allows unit tests to run in minimal environments without cv2/ultralytics
        pass


def promote_hci21_checkpoint(
    src: str | Path,
    *,
    source: str = "",
    active_model_path: str | Path | None = None,
    production_model_path: str | Path | None = None,
    requested_dest: str | Path | None = None,
    require_qa_gate: bool = False,
    qa_report_id: str | None = None,
    job_store: JobStore | None = None,
) -> dict[str, Any]:
    """
    Safely promote a checkpoint to `best_hci21.pt`.

    Safety invariants:
      1. Never writes `best_gdrive.pt` (raises ProductionModelProtectedError).
      2. If `require_qa_gate=True`, verifies a passing golden QA report in `job_store`.
      3. Invalidates in-memory YOLO cache ONLY after the copy succeeds.
    """
    prod_path = Path(production_model_path or PRODUCTION_MODEL_PATH)
    dest = Path(active_model_path or HCI21_ACTIVE_MODEL_PATH)

    if requested_dest and is_production_model_path(requested_dest, production_model_path=prod_path):
        raise ProductionModelProtectedError(
            f"Promotion to {prod_path.name} is permanently disabled in HCI_2.1 (production protected)."
        )

    if is_production_model_path(dest, production_model_path=prod_path):
        raise ProductionModelProtectedError(
            f"Refusing to promote: HCI21 destination resolves to {prod_path.name}"
        )

    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {src_path}")

    qa_metrics: dict[str, Any] = {}
    if require_qa_gate:
        if not qa_report_id or job_store is None:
            raise PromotionGateError(
                "Autonomous promotion requires a passing qa_report_id verified in JobStore."
            )
        report = job_store.get_qa_report(qa_report_id)
        if not report:
            raise PromotionGateError(f"QA report not found: {qa_report_id}")
        if not report.get("passed"):
            raise PromotionGateError(
                f"QA report {qa_report_id} did not pass (score={report.get('score')}); promotion blocked."
            )
        expected_ckpt = report.get("checkpoint_path")
        if expected_ckpt and Path(expected_ckpt).resolve() != src_path.resolve():
            raise PromotionGateError(
                f"QA report {qa_report_id} was generated for {expected_ckpt}, not {src_path}."
            )
        qa_metrics = report.get("report") or {}

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src_path), str(dest))
    if not dest.is_file():
        raise FileNotFoundError(f"promotion failed: destination missing after copy: {dest}")

    _invalidate_yolo_cache_safe()
    digest = file_sha256(dest)

    registry_entry = None
    if job_store is not None:
        registry_entry = job_store.register_model_promotion(
            checkpoint_path=str(dest),
            sha256=digest,
            source=source or str(src_path),
            qa_report_id=qa_report_id,
            metrics=qa_metrics,
        )

    note = (
        f"HCI_2.1 promoted -> {dest.name}"
        + (f" (from {source})" if source else "")
        + f" | production protected: {prod_path.name} untouched"
    )
    return {
        "ok": True,
        "active": str(dest),
        "source": str(src_path),
        "sha256": digest,
        "qa_report_id": qa_report_id,
        "registry_entry": registry_entry,
        "production_protected": True,
        "production_model": str(prod_path),
        "note": note,
    }


def list_candidate_checkpoints(
    dataset_dir: str | Path,
    *,
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Discover available checkpoints without ever marking best_gdrive.pt as promotable."""
    root = Path(project_root or PROJECT_ROOT)
    ds = Path(dataset_dir)
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(p: Path, label: str, *, read_only: bool = False) -> None:
        if not p.is_file():
            return
        rp = str(p.resolve())
        if rp in seen:
            return
        seen.add(rp)
        stat = p.stat()
        found.append(
            {
                "name": label,
                "path": str(p),
                "size_bytes": stat.st_size,
                "mtime": stat.st_mtime,
                "read_only": read_only,
                "promotable": not read_only and not is_production_model_path(p),
            }
        )

    _add(root / "best_hci21.pt", "best_hci21.pt (active HCI_2.1)")
    _add(root / "best_gdrive.pt", "best_gdrive.pt (production read-only)", read_only=True)

    runs_dir = ds / "runs"
    if runs_dir.is_dir():
        for pt in sorted(runs_dir.rglob("*.pt")):
            rel = pt.relative_to(runs_dir)
            _add(pt, f"runs/{rel.as_posix()}")

    return found
