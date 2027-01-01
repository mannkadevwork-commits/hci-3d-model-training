"""MLOps safety tests: best_gdrive.pt kill-switch, QA regression gate, and correction ledger."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agents.mlops_agent import MlopsActiveLearningAgent
from agents.qa_agent import QaCriticAgent
from logic.job_store import JobStore
from mcp_servers.common import MCPToolError
from mcp_servers.mlops_server import create_mlops_mcp_server
from mcp_servers.qa_server import create_qa_mcp_server


class TestMlopsSafetyGuard(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds = self.root / "gdrive_dataset"
        self.store = JobStore.for_dataset(self.ds)
        self.active_pt = self.root / "best_hci21.pt"
        self.prod_pt = self.root / "best_gdrive.pt"
        self.prod_pt.write_bytes(b"PRODUCTION_READONLY_WEIGHTS")

        self.candidate = self.ds / "runs" / "ft_01" / "weights" / "best.pt"
        self.candidate.parent.mkdir(parents=True, exist_ok=True)
        self.candidate.write_bytes(b"NEW_CANDIDATE_WEIGHTS")

        self.qa_mcp = create_qa_mcp_server(self.ds, job_store=self.store)
        self.mlops_mcp = create_mlops_mcp_server(
            self.ds,
            job_store=self.store,
            active_model_path=self.active_pt,
            production_model_path=self.prod_pt,
        )
        self.qa_agent = QaCriticAgent(self.qa_mcp)
        self.mlops_agent = MlopsActiveLearningAgent(self.mlops_mcp, self.qa_agent)

    def tearDown(self):
        self._tmp.cleanup()

    def test_promotion_blocked_without_passing_qa_report(self):
        # 1. Bogus QA report ID fails
        with self.assertRaises(MCPToolError) as ctx:
            self.mlops_mcp.call_tool(
                "promote_to_hci21_active",
                {"candidate_checkpoint": str(self.candidate), "qa_report_id": "qa_nonexistent"},
            )
        self.assertEqual(ctx.exception.code, "promotion_gate_failed")
        self.assertFalse(self.active_pt.exists())

        # 2. Failing QA report blocks promotion
        bad_qa = self.qa_agent.run_golden_benchmark(
            str(self.candidate),
            evaluated_metrics={"wall_recall_ratio": 0.40, "mapping_success_rate": 0.50},
        )
        self.assertFalse(bad_qa["passed"])
        with self.assertRaises(MCPToolError) as ctx2:
            self.mlops_mcp.call_tool(
                "promote_to_hci21_active",
                {"candidate_checkpoint": str(self.candidate), "qa_report_id": bad_qa["report_id"]},
            )
        self.assertEqual(ctx2.exception.code, "promotion_gate_failed")
        self.assertFalse(self.active_pt.exists())

    def test_best_gdrive_pt_is_permanently_protected(self):
        good_qa = self.qa_agent.run_golden_benchmark(
            str(self.candidate),
            evaluated_metrics={"wall_recall_ratio": 0.96, "mapping_success_rate": 0.95},
        )
        self.assertTrue(good_qa["passed"])

        # Attempting to target best_gdrive.pt explicitly MUST fail with 403
        with self.assertRaises(MCPToolError) as ctx:
            self.mlops_mcp.call_tool(
                "promote_to_hci21_active",
                {
                    "candidate_checkpoint": str(self.candidate),
                    "qa_report_id": good_qa["report_id"],
                    "requested_dest": str(self.prod_pt),
                },
            )
        self.assertEqual(ctx.exception.code, "production_model_protected")
        self.assertEqual(self.prod_pt.read_bytes(), b"PRODUCTION_READONLY_WEIGHTS")

        # Even if server active_model_path were misconfigured to best_gdrive.pt, kill-switch blocks it
        misconfigured = create_mlops_mcp_server(
            self.ds,
            job_store=self.store,
            active_model_path=self.prod_pt,
            production_model_path=self.prod_pt,
        )
        with self.assertRaises(MCPToolError) as ctx2:
            misconfigured.call_tool(
                "promote_to_hci21_active",
                {"candidate_checkpoint": str(self.candidate), "qa_report_id": good_qa["report_id"]},
            )
        self.assertEqual(ctx2.exception.code, "production_model_protected")
        self.assertEqual(self.prod_pt.read_bytes(), b"PRODUCTION_READONLY_WEIGHTS")

    def test_mlops_agent_human_approval_and_auto_promote_flows(self):
        # Proposal mode (auto_promote=False)
        proposal = self.mlops_agent.evaluate_and_promote_candidate(
            str(self.candidate),
            evaluated_metrics={"wall_recall_ratio": 0.95, "mapping_success_rate": 0.92},
            auto_promote=False,
        )
        self.assertEqual(proposal["decision"], "AWAITING_HUMAN_APPROVAL")
        self.assertFalse(proposal["promoted"])
        self.assertFalse(self.active_pt.exists())

        # Approved auto-promote mode writes best_hci21.pt and leaves best_gdrive.pt untouched
        promoted = self.mlops_agent.evaluate_and_promote_candidate(
            str(self.candidate),
            evaluated_metrics={"wall_recall_ratio": 0.95, "mapping_success_rate": 0.92},
            auto_promote=True,
        )
        self.assertEqual(promoted["decision"], "PROMOTED")
        self.assertTrue(promoted["promoted"])
        self.assertEqual(self.active_pt.read_bytes(), b"NEW_CANDIDATE_WEIGHTS")
        self.assertEqual(self.prod_pt.read_bytes(), b"PRODUCTION_READONLY_WEIGHTS")

        # Audit trail persisted in model_registry
        versions = self.mlops_mcp.read_resource("hci://models/versions")
        self.assertIn("best_hci21.pt", versions["text"])

    def test_durable_correction_ledger(self):
        self.mlops_mcp.call_tool("record_human_correction", {"basename": "floor_a"})
        self.mlops_mcp.call_tool("record_human_correction", {"basename": "floor_b"})
        q = self.mlops_agent.inspect_queue()
        self.assertEqual(q["basenames"], ["floor_a", "floor_b"])

        self.store.mark_corrections_consumed(["floor_a"], "run_001")
        q2 = self.mlops_agent.inspect_queue()
        self.assertEqual(q2["basenames"], ["floor_b"])


if __name__ == "__main__":
    unittest.main()
