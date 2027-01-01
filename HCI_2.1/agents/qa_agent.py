#!/usr/bin/env python3
"""Agent 5: Read-Only QA & Critic Agent (operates exclusively with qa:read scope)."""
from __future__ import annotations

from typing import Any

from mcp_servers.common import AuthContext, MCPServerApp


class QaCriticAgent:
    """Independent verifier that gates labels, audits IFC4 quality, and signs golden benchmarks."""

    def __init__(self, qa_mcp: MCPServerApp) -> None:
        self.mcp = qa_mcp
        # Strictly read-only scope: cannot mutate labels or promote models
        self.auth = AuthContext(
            principal="qa_critic_agent",
            scopes=frozenset({"qa:read"}),
        )

    def validate_labels(self, basename: str) -> dict[str, Any]:
        return self.mcp.call_tool("validate_labels_gate", {"basename": basename}, auth=self.auth)

    def audit_ifc(
        self,
        basename: str,
        *,
        job_id: str | None = None,
        ifc_result: dict[str, Any] | None = None,
        min_mapping_rate: float = 0.85,
    ) -> dict[str, Any]:
        return self.mcp.call_tool(
            "audit_ifc_quality",
            {
                "basename": basename,
                "job_id": job_id,
                "ifc_result": ifc_result,
                "min_mapping_rate": min_mapping_rate,
            },
            auth=self.auth,
        )

    def run_golden_benchmark(
        self,
        checkpoint_path: str,
        *,
        golden_basenames: list[str] | None = None,
        evaluated_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.mcp.call_tool(
            "run_golden_regression",
            {
                "checkpoint_path": checkpoint_path,
                "golden_basenames": golden_basenames,
                "evaluated_metrics": evaluated_metrics,
            },
            auth=self.auth,
        )
