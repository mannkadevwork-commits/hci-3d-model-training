"""Multi-agent Supervisor state machine and QA Critic self-healing repair loop tests."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from agents.supervisor import PipelineSupervisor


def _minimal_png_bytes(width: int = 1000, height: int = 800) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend = struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    return sig + ihdr + iend


class _ScriptedGeometryAgent:
    """Deterministic stub Geometry agent to test QA self-healing retry & escalation."""

    def __init__(self, ds_dir: Path, results_by_attempt: list[dict]):
        self.ds_dir = ds_dir
        self.results = results_by_attempt
        self.calls: list[dict] = []

    def build_ifc(self, basename: str, **kwargs):
        idx = min(len(self.calls), len(self.results) - 1)
        self.calls.append({"basename": basename, **kwargs})
        out = dict(self.results[idx])
        ifc_path = self.ds_dir / "output" / f"{basename}.ifc"
        ifc_path.parent.mkdir(parents=True, exist_ok=True)
        ifc_path.write_text("ISO-10303-21; /* mock IFC */", encoding="utf-8")
        out.setdefault("ifc_path", str(ifc_path))
        out.setdefault("download_url", f"/api/ifc/file/{basename}")
        return out


class TestSupervisorQaRepairLoop(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ds = Path(self._tmp.name) / "gdrive_dataset"
        (self.ds / "labels" / "train").mkdir(parents=True, exist_ok=True)
        # Seed pre-existing labels so tests run deterministically without GPU/YOLO weights
        (self.ds / "labels" / "train" / "plan_heal.txt").write_text(
            "3 0.1 0.1 0.9 0.1 0.9 0.12 0.1 0.12\n"
            "2 0.40 0.10 0.49 0.10 0.49 0.12 0.40 0.12\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_self_healing_recovers_on_second_attempt(self):
        geo = _ScriptedGeometryAgent(
            self.ds,
            results_by_attempt=[
                # Attempt 1 fails QA due to low opening mapping rate (0.50 < 0.85)
                {
                    "ok": True,
                    "ifc_walls": 4,
                    "mapped_openings": 1,
                    "unmapped_openings": 1,
                    "mapping_success_rate": 0.50,
                    "bbox_m": {"size_x_m": 10.0, "size_y_m": 8.0},
                },
                # Attempt 2 succeeds after QA repair directive
                {
                    "ok": True,
                    "ifc_walls": 4,
                    "mapped_openings": 2,
                    "unmapped_openings": 0,
                    "mapping_success_rate": 1.0,
                    "bbox_m": {"size_x_m": 10.0, "size_y_m": 8.0},
                },
            ],
        )
        sup = PipelineSupervisor(self.ds, geometry_agent=geo)
        job = sup.run_sync(
            filename="plan_heal.png",
            image_bytes=_minimal_png_bytes(1000, 800),
            annotations=[{"text": "Living Room"}, {"text": "3600 mm", "span_px": 180.0}],
            max_retries=2,
            skip_vision_if_labels_exist=True,
        )

        self.assertEqual(job["state"], "COMPLETED")
        self.assertEqual(job["retry_count"], 1)
        self.assertEqual(len(geo.calls), 2)
        self.assertAlmostEqual(job["meters_per_pixel"], 0.02, places=4)
        self.assertEqual(job["qa_report"]["verdict"], "PASS")

        # Verify durable SSE event history recorded REPAIRING -> COMPLETED
        events = sup.store.get_events(job["job_id"])
        stages = [e["stage"] for e in events]
        self.assertIn("CALIBRATING", stages)
        self.assertIn("REPAIRING", stages)
        self.assertEqual(stages[-1], "COMPLETED")

    def test_exhausted_retries_escalate_to_needs_human(self):
        geo = _ScriptedGeometryAgent(
            self.ds,
            results_by_attempt=[
                # Always fails QA with implausible 0.2m footprint + low mapping rate
                {
                    "ok": True,
                    "ifc_walls": 2,
                    "mapped_openings": 0,
                    "unmapped_openings": 3,
                    "mapping_success_rate": 0.0,
                    "bbox_m": {"size_x_m": 0.2, "size_y_m": 0.2},
                }
            ],
        )
        sup = PipelineSupervisor(self.ds, geometry_agent=geo)
        job = sup.run_sync(
            filename="plan_heal.png",
            image_bytes=_minimal_png_bytes(1000, 800),
            max_retries=2,
            skip_vision_if_labels_exist=True,
        )

        self.assertEqual(job["state"], "NEEDS_HUMAN")
        self.assertEqual(job["retry_count"], 2)
        self.assertEqual(len(geo.calls), 3)
        self.assertEqual(job["qa_report"]["verdict"], "REPAIR")
        self.assertGreaterEqual(len(job["qa_report"]["issues"]), 1)


if __name__ == "__main__":
    unittest.main()
