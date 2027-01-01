#!/usr/bin/env python3
"""Agent 2: Vision & Detection Agent (operates exclusively over hci-vision-mcp)."""
from __future__ import annotations

import base64
from typing import Any

from mcp_servers.common import AuthContext, MCPServerApp


class VisionAgent:
    """Least-privilege agent for floor-plan ingestion and adaptive YOLO/tiled-window inference."""

    def __init__(self, vision_mcp: MCPServerApp) -> None:
        self.mcp = vision_mcp
        self.auth = AuthContext(
            principal="vision_agent",
            scopes=frozenset({"vision:read", "vision:write"}),
        )

    def check_model(self) -> dict[str, Any]:
        return self.mcp.call_tool("resolve_active_model", {}, auth=self.auth)

    def ingest(self, filename: str, image_bytes: bytes, *, unique: bool = True) -> dict[str, Any]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        return self.mcp.call_tool(
            "ingest_floorplan",
            {"filename": filename, "image_base64": b64, "unique": unique},
            auth=self.auth,
        )

    def detect(self, basename: str, *, attempt: int = 0) -> dict[str, Any]:
        """
        Execute YOLO-seg + tiled Window pass.
        On repair retries (`attempt >= 1`), escalate to a denser 3x3 tile grid
        with lower window tile confidence for higher recall.
        """
        tile_grid = 2 if attempt == 0 else 3
        win_conf = 0.03 if attempt == 0 else 0.015
        return self.mcp.call_tool(
            "run_yolo_detection",
            {
                "basename": basename,
                "run_window_tiles": True,
                "tile_grid_rows": tile_grid,
                "tile_grid_cols": tile_grid,
                "window_tile_conf": win_conf,
            },
            auth=self.auth,
        )

    def inspect_labels(self, basename: str) -> dict[str, Any]:
        return self.mcp.call_tool("inspect_label_polygons", {"basename": basename}, auth=self.auth)
