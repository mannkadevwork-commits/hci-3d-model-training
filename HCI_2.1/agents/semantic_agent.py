#!/usr/bin/env python3
"""Agent 3: Semantic & Scale Calibration Agent (operates over hci-semantic-mcp)."""
from __future__ import annotations

from typing import Any

from mcp_servers.common import AuthContext, MCPServerApp


class SemanticScaleAgent:
    """Infers architectural scale, maps room labels to Uniclass IfcSpace, and populates IFC Psets."""

    def __init__(self, semantic_mcp: MCPServerApp) -> None:
        self.mcp = semantic_mcp
        self.auth = AuthContext(
            principal="semantic_agent",
            scopes=frozenset({"semantic:read", "semantic:write"}),
        )

    def enrich_and_calibrate(
        self,
        basename: str,
        *,
        explicit_mpp: float | None = None,
        annotations: list[dict[str, Any]] | None = None,
        image_wh: list[int] | None = None,
        force_door_prior: bool = False,
    ) -> dict[str, Any]:
        rooms: list[dict[str, Any]] = []
        dimensions: list[dict[str, Any]] = []

        if annotations:
            mapped = self.mcp.call_tool(
                "map_rooms_and_dimensions",
                {"basename": basename, "annotations": annotations},
                auth=self.auth,
            )
            rooms = mapped.get("rooms", [])
            dimensions = mapped.get("dimensions", [])

            # Persist Room Psets for every mapped Uniclass room
            for idx, rm in enumerate(rooms, start=1):
                self.mcp.call_tool(
                    "populate_ifc_psets",
                    {
                        "basename": basename,
                        "cls_name": "Room",
                        "idx": idx,
                        "subtype": rm.get("subtype", ""),
                        "psets": {
                            "Pset_SpaceCommon": {
                                "OccupancyType": rm.get("occupancy_type", "OTHER"),
                            }
                        },
                    },
                    auth=self.auth,
                )

        scale_args: dict[str, Any] = {
            "basename": basename,
            "explicit_mpp": None if force_door_prior else explicit_mpp,
            "annotations": None if force_door_prior else annotations,
            "image_wh": image_wh,
            "persist": True,
        }
        scale_res = self.mcp.call_tool("calibrate_scale_auto", scale_args, auth=self.auth)
        return {
            "ok": True,
            "basename": basename,
            "scale": scale_res,
            "rooms": rooms,
            "dimensions": dimensions,
        }
