#!/usr/bin/env python3
"""
Dual-provider Free AI VLM client for HCI_2.1 parallel floor-plan analysis.

Supports BOTH zero-cost providers behind `HCI21_VLM_PROVIDER`:
  - `gemini_free`  : Google AI Studio Gemini 2.5 Flash free tier (`GEMINI_API_KEY`)
  - `local_ollama` : Self-hosted Qwen2.5-VL / Florence via Ollama (`HCI21_OLLAMA_URL`, default http://127.0.0.1:11434)
  - `auto` (default): Tries `gemini_free` when `GEMINI_API_KEY` is set, automatically falls back
                      to `local_ollama` on quota/network error or when no Gemini key is set.
  - `mock`         : Deterministic offline provider for automated unit tests.

Includes:
  - Image downscaling (<= 1280px JPEG Q85) to minimize token/VRAM usage
  - SHA-256 disk caching under `{dataset_dir}/metadata/_vlm_cache/` (0 cost on repeat calls)
  - Strict taxonomy normalization via `logic.taxonomy_catalog`
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from logic.taxonomy_catalog import build_vlm_taxonomy_prompt, normalize_vlm_detection

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_FALLBACK_MODELS = ("gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:3b"
DEFAULT_OLLAMA_KEEP_ALIVE = "60s"
MAX_VLM_IMAGE_SIDE = 1280
MAX_OLLAMA_IMAGE_SIDE = 672
VLM_PROMPT_VERSION = "v2_bim_hierarchy"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _prepare_image_jpeg_b64(img_path: Path, *, max_side: int = MAX_VLM_IMAGE_SIDE) -> tuple[str, str, str]:
    """
    Return (base64_str, mime_type, raw_sha256).
    Downscales large images to <= max_side JPEG Q85 when cv2 is available
    to minimize VLM tokens and latency.
    """
    raw = img_path.read_bytes()
    digest = _sha256_bytes(raw)

    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            longest = max(h, w)
            if longest > max_side:
                scale = max_side / float(longest)
                img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                return base64.b64encode(buf.tobytes()).decode("ascii"), "image/jpeg", digest
    except Exception:
        pass

    ext = img_path.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")
    return base64.b64encode(raw).decode("ascii"), mime, digest


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON even if wrapped in ```json ... ``` fences."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                pass
    return {}


def _normalize_vlm_response(raw_obj: dict[str, Any], *, provider: str, model: str, cache_hit: bool = False) -> dict[str, Any]:
    dets: list[dict[str, Any]] = []
    for item in raw_obj.get("detections") or []:
        norm = normalize_vlm_detection(item)
        if norm is not None:
            dets.append(norm)

    # Ensure every named space in `spaces` also appears as a Room (class_id=0) detection
    spaces_clean: list[dict[str, Any]] = []
    existing_room_boxes = [d["bbox_xyxy_norm"] for d in dets if d["class_name"] == "Room"]
    for sp in raw_obj.get("spaces") or []:
        if not isinstance(sp, dict):
            continue
        sp_norm = normalize_vlm_detection(
            {
                "class_id": 0,
                "class_name": "Room",
                "subtype": sp.get("subtype") or sp.get("name") or "",
                "label_text": f"{sp.get('name') or sp.get('subtype') or 'Room'} {sp.get('dimensions_text') or ''}".strip(),
                "bbox_norm_1000": sp.get("bbox_norm_1000"),
                "bbox_xyxy_norm": sp.get("bbox_xyxy_norm"),
                "confidence": sp.get("confidence", 0.92),
            }
        )
        entry = {
            "name": str(sp.get("name") or sp.get("subtype") or "Room").strip(),
            "subtype": str(sp.get("subtype") or sp.get("name") or "").strip(),
            "dimensions_text": str(sp.get("dimensions_text") or "").strip(),
            "width_m": sp.get("width_m"),
            "depth_m": sp.get("depth_m"),
            "bbox_xyxy_norm": sp_norm["bbox_xyxy_norm"] if sp_norm else None,
        }
        spaces_clean.append(entry)
        if sp_norm is not None:
            # Add Room detection if not already covered by an identical box
            bx = sp_norm["bbox_xyxy_norm"]
            dup = any(
                abs(bx[0] - eb[0]) < 0.04 and abs(bx[1] - eb[1]) < 0.04
                and abs(bx[2] - eb[2]) < 0.04 and abs(bx[3] - eb[3]) < 0.04
                for eb in existing_room_boxes
            )
            if not dup:
                dets.append(sp_norm)
                existing_room_boxes.append(bx)

    unit_summary = raw_obj.get("unit_summary") if isinstance(raw_obj.get("unit_summary"), dict) else {}
    scale_clues = raw_obj.get("scale_clues") if isinstance(raw_obj.get("scale_clues"), list) else []
    room_texts = raw_obj.get("room_texts") if isinstance(raw_obj.get("room_texts"), list) else []
    return {
        "ok": True,
        "provider": provider,
        "model": model,
        "prompt_version": VLM_PROMPT_VERSION,
        "cache_hit": cache_hit,
        "unit_summary": unit_summary,
        "spaces": spaces_clean,
        "detections": dets,
        "detection_count": len(dets),
        "scale_clues": scale_clues,
        "room_texts": room_texts,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
    }


def _call_gemini_free(img_b64: str, mime: str, prompt: str, *, timeout_s: float = 60.0) -> dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    preferred = os.environ.get("HCI21_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    candidates_models = [preferred] + [m for m in GEMINI_FALLBACK_MODELS if m != preferred]
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": img_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    encoded = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for model in candidates_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = ""
            candidates = data.get("candidates") or []
            if candidates:
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            parsed = _extract_json_object(text)
            return _normalize_vlm_response(parsed, provider="gemini_free", model=model)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 404:
                continue
            raise
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def _call_local_ollama(img_b64: str, prompt: str, *, timeout_s: float = 150.0) -> dict[str, Any]:
    base_url = os.environ.get("HCI21_OLLAMA_URL", DEFAULT_OLLAMA_URL).strip().rstrip("/")
    model = os.environ.get("HCI21_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    keep_alive = os.environ.get("HCI21_OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE).strip() or DEFAULT_OLLAMA_KEEP_ALIVE
    url = f"{base_url}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": keep_alive,
        "options": {"temperature": 0.1, "num_ctx": 3072, "num_predict": 1200},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [img_b64],
            }
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    text = str((data.get("message") or {}).get("content") or data.get("response") or "")
    parsed = _extract_json_object(text)
    return _normalize_vlm_response(parsed, provider="local_ollama", model=model)


def get_vlm_provider_status() -> dict[str, Any]:
    """Report which free VLM providers are configured/reachable without spending tokens."""
    configured = os.environ.get("HCI21_VLM_PROVIDER", "auto").strip().lower() or "auto"
    gemini_ready = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    ollama_url = os.environ.get("HCI21_OLLAMA_URL", DEFAULT_OLLAMA_URL).strip().rstrip("/")
    ollama_ready = False
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=1.5) as r:
            ollama_ready = r.status == 200
    except Exception:
        ollama_ready = False

    return {
        "configured_mode": configured,
        "gemini_free": {
            "configured": gemini_ready,
            "model": os.environ.get("HCI21_GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        },
        "local_ollama": {
            "reachable": ollama_ready,
            "url": ollama_url,
            "model": os.environ.get("HCI21_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        },
    }


def analyze_floorplan_with_free_vlm(
    img_path: str | Path,
    *,
    dataset_dir: str | Path | None = None,
    provider: str | None = None,
    use_cache: bool = True,
    mock_payload: dict[str, Any] | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """
    Analyze a 2D floor plan with the configured free VLM (`auto` tries Gemini Free Tier
    first and falls back to local Ollama Qwen2.5-VL).

    Never raises on missing API key / offline Ollama in `auto` mode; returns
    `{"ok": False, "skipped": True, ...}` so the parallel YOLO pipeline continues cleanly.
    """
    path = Path(img_path)
    if not path.is_file():
        return {"ok": False, "skipped": False, "error": f"Image not found: {path}", "detections": []}

    mode = (provider or os.environ.get("HCI21_VLM_PROVIDER", "auto")).strip().lower()
    if mode == "mock" or mock_payload is not None:
        return _normalize_vlm_response(mock_payload or {}, provider="mock", model="mock-vlm")

    img_b64, mime, digest = _prepare_image_jpeg_b64(path)
    cache_file: Path | None = None
    if dataset_dir is not None:
        cache_dir = Path(dataset_dir) / "metadata" / "_vlm_cache"
        cache_file = cache_dir / f"{digest}_{mode}_{VLM_PROMPT_VERSION}.json"
        if use_cache and cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                cached["cache_hit"] = True
                return cached
            except Exception:
                pass

    prompt = build_vlm_taxonomy_prompt()
    errors: list[str] = []

    if mode == "gemini_free":
        order = ["gemini_free"]
    elif mode == "local_ollama":
        order = ["local_ollama"]
    else:
        # auto: prefer Gemini Free Tier when key is set, always keep local Ollama as fallback
        order = ["gemini_free", "local_ollama"] if os.environ.get("GEMINI_API_KEY", "").strip() else ["local_ollama", "gemini_free"]

    for cand in order:
        try:
            if cand == "gemini_free":
                res = _call_gemini_free(img_b64, mime, prompt, timeout_s=timeout_s)
            else:
                ol_b64, _, _ = _prepare_image_jpeg_b64(path, max_side=MAX_OLLAMA_IMAGE_SIDE)
                res = _call_local_ollama(ol_b64, prompt, timeout_s=max(timeout_s, 150.0))
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res
        except Exception as exc:
            errors.append(f"{cand}: {exc}")

    return {
        "ok": False,
        "skipped": True,
        "provider": mode,
        "detections": [],
        "detection_count": 0,
        "scale_clues": [],
        "room_texts": [],
        "errors": errors,
        "note": "No free VLM provider available (set GEMINI_API_KEY or run local Ollama with qwen2.5vl:3b).",
    }
