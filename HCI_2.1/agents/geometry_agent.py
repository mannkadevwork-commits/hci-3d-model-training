#!/usr/bin/env python3
"""Agent 4: Geometry & BIM Reconstruction Agent (operates over hci-geometry-ifc-mcp)."""
from __future__ import annotations

from typing import Any

from mcp_servers.common import AuthContext, MCPServerApp


class GeometryBimAgent:
    """Reconstructs wall topology and exports IFC4 + Psets via hci-geometry-ifc-mcp."""

    def __init__(self, geometry_mcp: MCPServerApp) -> None:
        self.mcp = geometry_mcp
        self.auth = AuthContext(
            principal="geometry_agent",
            scopes=frozenset({"geometry:read", "geometry:write"}),
        )

    def build_ifc(
        self,
        basename: str,
        *,
        meters_per_pixel: float | None = None,
        enable_p5b: bool = True,
        enable_wall_connect: bool = True,
        attach_psets: bool = True,
        include_spaces: bool = True,
    ) -> dict[str, Any]:
        return self.mcp.call_tool(
            "generate_ifc4_model",
            {
                "basename": basename,
                "meters_per_pixel": meters_per_pixel,
                "enable_p5b": enable_p5b,
                "enable_wall_connect": enable_wall_connect,
                "attach_psets": attach_psets,
                "include_spaces": include_spaces,
            },
            auth=self.auth,
        )

    def inspect_diagnostics(self, basename: str) -> dict[str, Any]:
        return self.mcp.call_tool("get_ifc_diagnostics", {"basename": basename}, auth=self.auth)
