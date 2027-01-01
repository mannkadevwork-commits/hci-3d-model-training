#!/usr/bin/env python3
"""Agent 6: Active Learning & MLOps Agent (operates over hci-mlops-mcp + QaCriticAgent)."""
from __future__ import annotations

from typing import Any

from agents.qa_agent import QaCriticAgent
from mcp_servers.common import AuthContext, MCPServerApp


class MlopsActiveLearningAgent:
    """
    Monitors the durable human-correction ledger, launches fine-tuning runs,
    verifies candidate checkpoints via QaCriticAgent, and promotes safely to
    `best_hci21.pt` (never `best_gdrive.pt`).
    """

    def __init__(self, mlops_mcp: MCPServerApp, qa_agent: QaCriticAgent) -> None:
        self.mcp = mlops_mcp
        self.qa = qa_agent
        self.auth = AuthContext(
            principal="mlops_agent",
            scopes=frozenset({"mlops:read", "mlops:write", "mlops:train", "mlops:promote"}),
        )

    def inspect_queue(self) -> dict[str, Any]:
        return self.mcp.call_tool("list_correction_queue", {"unconsumed_only": True}, auth=self.auth)

    def evaluate_and_promote_candidate(
        self,
        candidate_checkpoint: str,
        *,
        golden_basenames: list[str] | None = None,
        evaluated_metrics: dict[str, Any] | None = None,
        auto_promote: bool = False,
        source: str = "mlops_agent",
    ) -> dict[str, Any]:
        """
        Run golden regression via the independent QA Critic Agent.
        Only promotes to `best_hci21.pt` if QA passes AND `auto_promote=True`;
        otherwise returns an `AWAITING_APPROVAL` proposal with the signed `qa_report_id`.
        """
        qa_res = self.qa.run_golden_benchmark(
            candidate_checkpoint,
            golden_basenames=golden_basenames,
            evaluated_metrics=evaluated_metrics,
        )
        if not qa_res.get("passed"):
            return {
                "ok": False,
                "decision": "REJECTED_BY_QA",
                "qa_report": qa_res,
                "promoted": False,
            }

        if not auto_promote:
            return {
                "ok": True,
                "decision": "AWAITING_HUMAN_APPROVAL",
                "candidate_checkpoint": candidate_checkpoint,
                "qa_report_id": qa_res["report_id"],
                "qa_report": qa_res,
                "promoted": False,
            }

        promo = self.mcp.call_tool(
            "promote_to_hci21_active",
            {
                "candidate_checkpoint": candidate_checkpoint,
                "qa_report_id": qa_res["report_id"],
                "source": source,
            },
            auth=self.auth,
        )
        return {
            "ok": True,
            "decision": "PROMOTED",
            "qa_report_id": qa_res["report_id"],
            "qa_report": qa_res,
            "promotion": promo,
            "promoted": True,
        }
