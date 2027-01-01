#!/usr/bin/env python3
"""
MCP Server 3: `hci-geometry-ifc-mcp` (Topology Reconstruction & IFC4 Export).

Wraps HCI_2.1's verified geometry & BIM pipeline:
  - logic/ifc_service.py
  - logic/ifc_pipeline.py
  - logic/wall_connect.py
  - logic/p5b_skeleton.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from logic.dataset_io import (
    ensure_dataset_dirs,
    ifc_debug_dir,
    ifc_file_path,
    label_train_path,
    resolve_image_for_basename,
)
from mcp_servers.common import MCPServerApp, MCPToolError, resolve_default_dataset_dir, validate_basename


def create_geometry_ifc_mcp_server(dataset_dir: str | Path | None = None) -> MCPServerApp:
    ds_dir = Path(dataset_dir) if dataset_dir else resolve_default_dataset_dir()
    ensure_dataset_dirs(ds_dir)

    server = MCPServerApp(
        "hci-geometry-ifc-mcp",
        description="Wall topology reconstruction (P2-P5B), opening association, and IFC4 BIM export.",
    )

    @server.tool(
        name="generate_ifc4_model",
        description="Generate IFC4 walls, openings, doors, windows, junctions, and optional spaces/Psets.",
        required_scope="geometry:write",
    )
    def generate_ifc4_model(
        basename: str,
        meters_per_pixel: float | None = None,
        enable_p5b: bool = True,
        enable_wall_connect: bool = True,
        attach_psets: bool = True,
        include_spaces: bool = True,
    ) -> dict[str, Any]:
        validate_basename(basename)
        lbl = label_train_path(ds_dir, basename)
        if not lbl.is_file():
            raise MCPToolError(f"Labels missing for '{basename}'", code="labels_missing", status_code=404)
        img = resolve_image_for_basename(ds_dir, basename)
        if img is None:
            raise MCPToolError(f"Image missing for '{basename}'", code="image_missing", status_code=404)

        from logic.ifc_service import generate_ifc_for_basename

        old_p5b = os.environ.get("HCI21_ENABLE_P5B")
        old_wc = os.environ.get("HCI21_CONNECT_WALLS")
        os.environ["HCI21_ENABLE_P5B"] = "1" if enable_p5b else "0"
        os.environ["HCI21_CONNECT_WALLS"] = "1" if enable_wall_connect else "0"
        try:
            result = generate_ifc_for_basename(
                ds_dir,
                basename,
                meters_per_pixel=meters_per_pixel,
                attach_psets=attach_psets,
                include_spaces=include_spaces,
            )
        except Exception as exc:
            raise MCPToolError(
                f"IFC generation failed for '{basename}': {exc}",
                code="ifc_generation_failed",
                status_code=500,
            ) from exc
        finally:
            if old_p5b is None:
                os.environ.pop("HCI21_ENABLE_P5B", None)
            else:
                os.environ["HCI21_ENABLE_P5B"] = old_p5b
            if old_wc is None:
                os.environ.pop("HCI21_CONNECT_WALLS", None)
            else:
                os.environ["HCI21_CONNECT_WALLS"] = old_wc

        return result

    @server.tool(
        name="get_ifc_diagnostics",
        description="Read generated wall graph, opening-wall map, and IFC file summary for a basename.",
        required_scope="geometry:read",
        read_only=True,
    )
    def get_ifc_diagnostics(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        out_ifc = ifc_file_path(ds_dir, basename)
        dbg = ifc_debug_dir(ds_dir, basename)
        wg_path = dbg / f"{basename}_wall_graph_m.json"
        om_path = dbg / f"{basename}_opening_wall_map.json"

        wall_graph = json.loads(wg_path.read_text(encoding="utf-8")) if wg_path.is_file() else None
        opening_map = json.loads(om_path.read_text(encoding="utf-8")) if om_path.is_file() else None

        return {
            "ok": True,
            "basename": basename,
            "ifc_exists": out_ifc.is_file(),
            "ifc_path": str(out_ifc),
            "ifc_size_bytes": out_ifc.stat().st_size if out_ifc.is_file() else 0,
            "download_url": f"/api/ifc/file/{basename}",
            "wall_segments": len((wall_graph or {}).get("segments", [])),
            "junctions": len((wall_graph or {}).get("junctions", [])),
            "mapping_success_rate": (opening_map or {}).get("mapping_success_rate"),
            "mapped_openings": (opening_map or {}).get("successfully_mapped"),
            "unmapped_openings": (opening_map or {}).get("unmapped_count"),
            "geometry_fingerprint": (opening_map or {}).get("geometry_fingerprint"),
            "wall_graph_diagnostics": (wall_graph or {}).get("diagnostics"),
            "opening_diagnostics": (opening_map or {}).get("diagnostics"),
        }

    @server.resource(
        "hci://ifc/file/{basename}",
        name="ifc_artifact",
        description="IFC4 file metadata and download path.",
        mime_type="application/json",
        required_scope="geometry:read",
    )
    def read_ifc_resource(basename: str) -> dict[str, Any]:
        validate_basename(basename)
        p = ifc_file_path(ds_dir, basename)
        if not p.is_file():
            raise MCPToolError(f"IFC not found for '{basename}'", code="ifc_missing", status_code=404)
        return {
            "basename": basename,
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "download_url": f"/api/ifc/file/{basename}",
        }

    @server.resource(
        "hci://ifc/diagnostics/{basename}",
        name="ifc_diagnostics",
        description="Wall graph and opening mapping debug JSON.",
        mime_type="application/json",
        required_scope="geometry:read",
    )
    def read_ifc_diag_resource(basename: str) -> dict[str, Any]:
        return get_ifc_diagnostics(basename)

    return server


if __name__ == "__main__":
    create_geometry_ifc_mcp_server().run_cli()
