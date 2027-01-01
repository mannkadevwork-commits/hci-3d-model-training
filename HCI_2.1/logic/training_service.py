#!/usr/bin/env python3
"""
Reusable training, subset assembly, and SWA model-merging service for HCI_2.1.

Decouples training orchestration from FastAPI globals so both `web/server.py`
and `hci-mlops-mcp` share one concurrency-safe implementation.
"""
from __future__ import annotations

import datetime as _dt
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from config.classes import CLASS_IDS
from logic.dataset_io import IMG_EXTS

ProgressCallback = Callable[[str], None]


class TrainingBusyError(RuntimeError):
    """Raised when another training job already holds the GPU training lock."""


class TrainingCoordinator:
    """Atomic single-GPU training lock with status introspection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_job: dict[str, Any] | None = None

    @property
    def is_busy(self) -> bool:
        return self._lock.locked()

    @property
    def active_job(self) -> dict[str, Any] | None:
        return dict(self._active_job) if self._active_job else None

    def acquire(self, job_meta: dict[str, Any]) -> None:
        if not self._lock.acquire(blocking=False):
            raise TrainingBusyError("A training job is already running.")
        self._active_job = dict(job_meta)

    def release(self) -> None:
        self._active_job = None
        if self._lock.locked():
            self._lock.release()


_GLOBAL_COORDINATOR = TrainingCoordinator()


def get_training_coordinator() -> TrainingCoordinator:
    return _GLOBAL_COORDINATOR


def resolve_finetune_image(
    stem: str,
    img_dir: str | Path,
    raw_dir: str | Path,
) -> Path | None:
    """
    Resolve image for a label stem during fine-tuning subset construction.
    Prefers `images/train/<stem><ext>`, then falls back to `images_raw/<stem><ext>`.
    """
    img_d = Path(img_dir)
    raw_d = Path(raw_dir)
    for folder in (img_d, raw_d):
        if not folder.is_dir():
            continue
        for ext in sorted(IMG_EXTS):
            cand = folder / f"{stem}{ext}"
            if cand.is_file():
                return cand
            cand_up = folder / f"{stem}{ext.upper()}"
            if cand_up.is_file():
                return cand_up
    return None


def build_finetune_subset(
    dataset_dir: str | Path,
    selected_basenames: list[str] | None = None,
) -> dict[str, Any]:
    """
    Build an isolated temporary YOLO-seg dataset directory + dataset.yaml
    containing the requested corrected basenames (or all labelled files).

    Caller is responsible for cleaning up `subset_dir` when done.
    """
    ds = Path(dataset_dir)
    lbl_dir = ds / "labels" / "train"
    img_dir = ds / "images" / "train"
    raw_dir = ds / "images_raw"

    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Label directory not found: {lbl_dir}")

    if selected_basenames:
        label_files = [lbl_dir / f"{b}.txt" for b in selected_basenames if (lbl_dir / f"{b}.txt").is_file()]
    else:
        label_files = sorted(lbl_dir.glob("*.txt"))

    if not label_files:
        raise ValueError("No matching label files found for fine-tuning subset.")

    subset_dir = Path(tempfile.mkdtemp(prefix="hci21_ft_subset_"))
    sub_imgs = subset_dir / "images" / "train"
    sub_lbls = subset_dir / "labels" / "train"
    sub_imgs.mkdir(parents=True, exist_ok=True)
    sub_lbls.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    missing_images: list[str] = []

    for lf in label_files:
        src_img = resolve_finetune_image(lf.stem, img_dir, raw_dir)
        if src_img is None:
            missing_images.append(lf.stem)
            continue
        shutil.copy2(str(lf), str(sub_lbls / lf.name))
        shutil.copy2(str(src_img), str(sub_imgs / src_img.name))
        copied.append(lf.stem)

    if not copied:
        shutil.rmtree(str(subset_dir), ignore_errors=True)
        raise FileNotFoundError(
            f"None of the selected labels have matching images (missing: {missing_images[:10]})."
        )

    yaml_path = subset_dir / "dataset.yaml"
    lines = [
        f"path: {subset_dir.as_posix()}",
        "train: images/train",
        "val: images/train",
        "test: images/train",
        "",
        f"nc: {len(CLASS_IDS)}",
        "",
        "names:",
    ]
    for name, idx in sorted(CLASS_IDS.items(), key=lambda kv: kv[1]):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "subset_dir": str(subset_dir),
        "yaml_path": str(yaml_path),
        "copied_basenames": copied,
        "missing_images": missing_images,
    }


def swa_merge_checkpoints(
    model_a: str | Path,
    model_b: str | Path,
    *,
    output_dir: str | Path,
    alpha: float = 0.5,
    name: str = "merged",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Weight-average two YOLO PyTorch checkpoints: merged = alpha*A + (1-alpha)*B."""
    import torch

    pa = Path(model_a)
    pb = Path(model_b)
    if not pa.is_file():
        raise FileNotFoundError(f"model_a not found: {pa}")
    if not pb.is_file():
        raise FileNotFoundError(f"model_b not found: {pb}")
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError("alpha must be within [0.0, 1.0]")

    def _emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    _emit(f"Merging checkpoints (alpha={alpha}): {pa.name} + {pb.name}")
    ckpt_a = torch.load(str(pa), map_location="cpu")
    ckpt_b = torch.load(str(pb), map_location="cpu")

    sd_a = ckpt_a["model"].state_dict() if hasattr(ckpt_a.get("model", ""), "state_dict") else ckpt_a["model"]
    sd_b = ckpt_b["model"].state_dict() if hasattr(ckpt_b.get("model", ""), "state_dict") else ckpt_b["model"]

    merged_sd = {}
    mismatched = 0
    for key in sd_a:
        if key in sd_b:
            ta = sd_a[key].float()
            tb = sd_b[key].float()
            if ta.shape == tb.shape:
                merged_sd[key] = (alpha * ta + (1.0 - alpha) * tb).to(sd_a[key].dtype)
            else:
                merged_sd[key] = ta.to(sd_a[key].dtype)
                mismatched += 1
        else:
            merged_sd[key] = sd_a[key]

    merged_ckpt = dict(ckpt_a)
    if hasattr(ckpt_a.get("model", ""), "load_state_dict"):
        ckpt_a["model"].load_state_dict(merged_sd)
        merged_ckpt["model"] = ckpt_a["model"]
    else:
        merged_ckpt["model"] = merged_sd

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in (name or "merged"))
    out_dir = Path(output_dir) / f"{safe_name}_{ts}" / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "best.pt"
    torch.save(merged_ckpt, str(out_path))
    _emit(f"Saved merged checkpoint: {out_path}")

    return {
        "ok": True,
        "checkpoint_path": str(out_path),
        "alpha": float(alpha),
        "model_a": str(pa),
        "model_b": str(pb),
        "shape_mismatches": mismatched,
    }


def run_finetune_job(
    dataset_dir: str | Path,
    *,
    base_model: str | Path,
    selected_basenames: list[str] | None = None,
    epochs: int = 5,
    batch: int = 2,
    imgsz: int = 640,
    run_name: str | None = None,
    coordinator: TrainingCoordinator | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run an isolated YOLO-seg fine-tune job and return candidate checkpoint metadata."""
    from ultralytics import YOLO

    coord = coordinator or _GLOBAL_COORDINATOR
    ds = Path(dataset_dir)
    base = Path(base_model)
    if not base.is_file() and str(base_model) != "yolov8n-seg.pt":
        raise FileNotFoundError(f"Base model not found: {base_model}")

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    rname = run_name or f"finetune_mcp_{ts}"

    coord.acquire(
        {
            "run_name": rname,
            "base_model": str(base_model),
            "epochs": int(epochs),
            "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
    )
    subset_dir: str | None = None
    try:
        subset = build_finetune_subset(ds, selected_basenames)
        subset_dir = subset["subset_dir"]
        if progress_cb:
            progress_cb(
                f"Starting fine-tune '{rname}' on {len(subset['copied_basenames'])} image(s) "
                f"from {Path(base_model).name}"
            )
        model = YOLO(str(base_model))
        runs_project = ds / "runs"
        runs_project.mkdir(parents=True, exist_ok=True)
        model.train(
            data=subset["yaml_path"],
            epochs=int(epochs),
            batch=int(batch),
            imgsz=int(imgsz),
            project=str(runs_project),
            name=rname,
            exist_ok=True,
        )
        candidate = runs_project / rname / "weights" / "best.pt"
        if not candidate.is_file():
            candidate = runs_project / rname / "weights" / "last.pt"
        return {
            "ok": candidate.is_file(),
            "run_name": rname,
            "checkpoint_path": str(candidate) if candidate.is_file() else None,
            "trained_basenames": subset["copied_basenames"],
            "missing_images": subset["missing_images"],
            "epochs": int(epochs),
            "batch": int(batch),
            "imgsz": int(imgsz),
        }
    finally:
        if subset_dir:
            shutil.rmtree(subset_dir, ignore_errors=True)
        coord.release()
