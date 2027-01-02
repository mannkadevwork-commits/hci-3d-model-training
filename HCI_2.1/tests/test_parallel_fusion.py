"""Tests for 17-class/54-subtype IFC taxonomy, dual VLM adapter (Gemini+Ollama), and ensemble fusion."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agents.supervisor import PipelineSupervisor
from config.classes import CLASS_NAMES
from logic.ensemble_fusion import fuse_detections, fuse_saved_labels_with_vlm, parse_yolo_seg_lines
from logic.free_vlm_client import analyze_floorplan_with_free_vlm
from logic.taxonomy_catalog import (
    build_vlm_taxonomy_prompt,
    get_taxonomy_catalog,
    normalize_vlm_detection,
)
from mcp_servers.semantic_server import create_semantic_mcp_server


def _minimal_png_bytes(width: int = 1000, height: int = 800) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend = struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    return sig + ihdr + iend


class _MockGeometryAgent:
    def __init__(self, ds_dir: Path) -> None:
        self.ds_dir = ds_dir

    def build_ifc(self, basename: str, **kwargs):
        out = self.ds_dir / "output" / f"{basename}.ifc"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("ISO-10303-21; /* mock IFC */", encoding="utf-8")
        return {
            "ok": True,
            "ifc_path": str(out),
            "download_url": f"/api/ifc/file/{basename}",
            "ifc_walls": 4,
            "mapped_openings": 2,
            "unmapped_openings": 0,
            "mapping_success_rate": 1.0,
            "bbox_m": {"size_x_m": 10.0, "size_y_m": 8.0},
        }


class TestParallelFreeAiFusion(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ds = Path(self._tmp.name) / "gdrive_dataset"
        (self.ds / "images_raw").mkdir(parents=True, exist_ok=True)
        (self.ds / "labels" / "train").mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_taxonomy_covers_all_17_classes_and_54_correct_labels_options(self):
        cat = get_taxonomy_catalog()
        self.assertEqual(cat["class_count"], 17)
        self.assertEqual(cat["option_count"], 54)
        self.assertEqual([c["class_name"] for c in cat["classes"]], CLASS_NAMES)

        prompt = build_vlm_taxonomy_prompt()
        for cls_name in CLASS_NAMES:
            self.assertIn(cls_name, prompt)
        for sample_sub in ("Master Bedroom", "Exterior", "Single Swing", "WC / Toilet", "AC Unit", "Sofa", "Spiral"):
            self.assertIn(sample_sub, prompt)

        # Subtype alias normalization
        d1 = normalize_vlm_detection({"class_name": "WC / Toilet", "bbox_norm_1000": [100, 100, 200, 200]})
        self.assertIsNotNone(d1)
        self.assertEqual(d1["class_name"], "FlowTerminal")
        self.assertEqual(d1["subtype"], "WC / Toilet")

        d2 = normalize_vlm_detection({"class_name": "Sofa", "box_2d": [300, 300, 450, 550], "confidence": 0.88})
        self.assertIsNotNone(d2)
        self.assertEqual(d2["class_name"], "Furniture")
        self.assertEqual(d2["subtype"], "Sofa")

    def test_dual_provider_auto_fallback_and_sha256_cache(self):
        img = self.ds / "images_raw" / "plan_vlm.png"
        img.write_bytes(_minimal_png_bytes(1000, 800))

        fake_ollama_resp = {
            "ok": True,
            "provider": "local_ollama",
            "model": "qwen2.5vl:7b",
            "cache_hit": False,
            "detections": [
                normalize_vlm_detection(
                    {"class_id": 11, "class_name": "Furniture", "subtype": "Bed", "bbox_norm_1000": [200, 200, 400, 400]}
                )
            ],
            "detection_count": 1,
            "scale_clues": [],
            "room_texts": [],
        }

        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "fake_key", "HCI21_VLM_PROVIDER": "auto"}):
            with mock.patch("logic.free_vlm_client._call_gemini_free", side_effect=RuntimeError("429 quota")), \
                 mock.patch("logic.free_vlm_client._call_local_ollama", return_value=fake_ollama_resp) as m_ol:
                # 1st call: Gemini fails -> falls back cleanly to local Ollama
                r1 = analyze_floorplan_with_free_vlm(img, dataset_dir=self.ds)
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["provider"], "local_ollama")
                self.assertFalse(r1["cache_hit"])
                self.assertEqual(m_ol.call_count, 1)

                # 2nd call: hits SHA-256 disk cache (0 provider calls!)
                r2 = analyze_floorplan_with_free_vlm(img, dataset_dir=self.ds)
                self.assertTrue(r2["ok"])
                self.assertTrue(r2["cache_hit"])
                self.assertEqual(m_ol.call_count, 1)

    def test_fusion_consensus_low_conf_vlm_override_conflict_and_17class_recovery(self):
        yolo_lines = [
            "3 0.10 0.10 0.90 0.10 0.90 0.125 0.10 0.125",  # Wall (conf 0.85 -> consensus)
            "1 0.20 0.20 0.40 0.20 0.40 0.40 0.20 0.40",    # Window (low conf 0.18 -> VLM Bed override!)
            "2 0.50 0.85 0.60 0.85 0.60 0.90 0.50 0.90",    # Door (high conf 0.80 -> conflict vs VLM Window)
        ]
        yolo_dets = parse_yolo_seg_lines(yolo_lines, confidences=[0.85, 0.18, 0.80])

        vlm_dets = [
            # Agrees with Wall -> verified_consensus + Exterior subtype + Pset
            {
                "class_id": 3, "class_name": "Wall", "subtype": "Exterior",
                "bbox_norm_1000": [100, 100, 125, 900], "confidence": 0.91,
                "pset_hints": {"IsExternal": True},
            },
            # Overlaps low-conf YOLO Window (0.18 < 0.25) -> AUTO-PREFER VLM Furniture/Bed!
            {
                "class_id": 11, "class_name": "Furniture", "subtype": "Bed",
                "bbox_norm_1000": [200, 200, 400, 400], "confidence": 0.90,
                "pset_hints": {"BedSize": "Queen"},
            },
            # Overlaps high-conf YOLO Door (0.80 >= 0.25) -> conflict_review (Red)
            {
                "class_id": 1, "class_name": "Window", "subtype": "Sliding",
                "bbox_norm_1000": [850, 500, 900, 600], "confidence": 0.72,
            },
            # Unmatched VLM detections across extra IFC classes -> vlm_recovered (Amber)
            {
                "class_id": 0, "class_name": "Room", "subtype": "Master Bedroom",
                "bbox_norm_1000": [150, 150, 500, 500], "confidence": 0.93,
            },
            {
                "class_id": 15, "class_name": "FlowTerminal", "subtype": "WC / Toilet",
                "bbox_norm_1000": [650, 700, 730, 770], "confidence": 0.86,
            },
            {
                "class_id": 14, "class_name": "ElectricAppliance", "subtype": "AC Unit",
                "bbox_norm_1000": [130, 700, 165, 820], "confidence": 0.81,
            },
        ]

        fused = fuse_detections(yolo_dets, vlm_dets, yolo_low_conf_threshold=0.25)
        sc = fused["status_counts"]
        self.assertEqual(sc["verified_consensus"], 1)
        self.assertEqual(sc["vlm_override"], 1)
        self.assertEqual(sc["conflict_review"], 1)
        self.assertEqual(sc["vlm_recovered"], 3)
        self.assertEqual(fused["total_fused"], 6)

        # Verify low-conf YOLO Window was auto-overridden to Furniture (Bed)
        override_item = [i for i in fused["items"] if i["status"] == "vlm_override"][0]
        self.assertEqual(override_item["class_name"], "Furniture")
        self.assertEqual(override_item["subtype"], "Bed")

        # Verify high-conf YOLO Door remained Door and flagged conflict_review
        conflict_item = [i for i in fused["items"] if i["status"] == "conflict_review"][0]
        self.assertEqual(conflict_item["class_name"], "Door")
        self.assertEqual(conflict_item["badge"], "red")

        # Verify IFC Psets pre-filled for consensus + override + recovered items
        self.assertIn("Wall_1", fused["ifc_props"])
        self.assertTrue(fused["ifc_props"]["Wall_1"]["psets"]["Pset_WallCommon"]["IsExternal"])
        self.assertIn("Furniture_1", fused["ifc_props"])
        self.assertIn("FlowTerminal_1", fused["ifc_props"])

    def test_parallel_supervisor_runs_vlm_fusion_and_persists_all_outputs(self):
        # Seed pre-existing wall+door YOLO label so Supervisor runs without real GPU weights
        (self.ds / "labels" / "train" / "plan_par.txt").write_text(
            "3 0.10 0.10 0.90 0.10 0.90 0.125 0.10 0.125\n"
            "2 0.45 0.10 0.54 0.10 0.54 0.125 0.45 0.125\n",
            encoding="utf-8",
        )
        mock_vlm = {
            "scale_clues": [{"text": "3600 mm", "span_px": 180.0}],
            "room_texts": [{"text": "Master Bedroom"}],
            "detections": [
                {"class_id": 3, "class_name": "Wall", "subtype": "Exterior", "bbox_norm_1000": [100, 100, 125, 900], "confidence": 0.92},
                {"class_id": 11, "class_name": "Furniture", "subtype": "Sofa", "bbox_norm_1000": [300, 200, 450, 450], "confidence": 0.88},
                {"class_id": 15, "class_name": "FlowTerminal", "subtype": "Kitchen Sink", "bbox_norm_1000": [600, 700, 680, 780], "confidence": 0.85},
            ],
        }

        sup = PipelineSupervisor(self.ds, geometry_agent=_MockGeometryAgent(self.ds))
        job = sup.run_sync(
            filename="plan_par.png",
            image_bytes=_minimal_png_bytes(1000, 800),
            skip_vision_if_labels_exist=True,
            enable_parallel_vlm=True,
            vlm_provider="mock",
            vlm_mock_payload=mock_vlm,
        )
        self.assertEqual(job["state"], "COMPLETED")
        self.assertAlmostEqual(job["meters_per_pixel"], 0.02, places=4)

        # Verify fused outputs persisted on disk
        fusion_json = self.ds / "metadata" / "plan_par_fusion.json"
        self.assertTrue(fusion_json.is_file())
        fdoc = json.loads(fusion_json.read_text(encoding="utf-8"))
        self.assertEqual(fdoc["status_counts"]["verified_consensus"], 1)
        self.assertEqual(fdoc["status_counts"]["vlm_recovered"], 2)
        self.assertIn("Furniture", fdoc["class_counts"])
        self.assertIn("FlowTerminal", fdoc["class_counts"])

        # Verify SSE event log includes fusion_complete
        events = sup.store.get_events(job["job_id"])
        self.assertIn("fusion_complete", [e["event_type"] for e in events])

        # Verify semantic MCP server exposes taxonomy & fusion resource
        sem_mcp = create_semantic_mcp_server(self.ds)
        tax = sem_mcp.call_tool("get_ifc_taxonomy_catalog", {})
        self.assertEqual(tax["taxonomy"]["option_count"], 54)
        fres = sem_mcp.read_resource("hci://fusion/plan_par")
        self.assertIn("Kitchen Sink", fres["text"])

    def test_zero_wall_yolo_still_recovers_full_walls_and_rooms_from_vlm(self):
        """Regression guard: even when YOLO produces 0 Walls (like train-9), fusion recovers VLM Walls."""
        fused = fuse_detections(
            yolo_detections=[],
            vlm_detections=[
                {"class_id": 3, "class_name": "Wall", "subtype": "Exterior", "bbox_norm_1000": [100, 100, 125, 900], "confidence": 0.91},
                {"class_id": 3, "class_name": "Wall", "subtype": "Interior", "bbox_norm_1000": [100, 500, 900, 520], "confidence": 0.89},
                {"class_id": 0, "class_name": "Room", "subtype": "Living Room", "bbox_norm_1000": [130, 130, 880, 495], "confidence": 0.93},
            ],
        )
        self.assertEqual(fused["class_counts"].get("Wall"), 2)
        self.assertEqual(fused["class_counts"].get("Room"), 1)
        self.assertEqual(fused["status_counts"]["vlm_recovered"], 3)
        self.assertEqual(len(fused["yolo_lines"]), 3)

    def test_wall_strip_decomposition_noise_suppression_and_imperial_room_scale(self):
        from logic.ensemble_fusion import build_bim_hierarchy_report, sanitize_vlm_detections
        from logic.floor_plan_analyzer import estimate_scale_from_room_dimensions, parse_room_dimension_pair_m

        # 1. Imperial room dimension parser (Birla Trimaya style)
        pair = parse_room_dimension_pair_m("10'0\" x 12'0\"")
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair[0], 3.048, places=2)
        self.assertAlmostEqual(pair[1], 3.6576, places=2)

        est = estimate_scale_from_room_dimensions(
            [
                {"name": "Living", "dimensions_text": "10'0\" x 12'0\"", "bbox_xyxy_norm": [0.5, 0.4, 0.8048, 0.76576]},
                {"name": "Toilet", "dimensions_text": "4'11\" x 7'1\"", "bbox_xyxy_norm": [0.2, 0.2, 0.3499, 0.4159]},
            ],
            image_w=1000,
            image_h=1000,
        )
        self.assertIsNotNone(est)
        self.assertEqual(est["confidence"], "high")
        self.assertAlmostEqual(est["meters_per_pixel"], 0.01, places=3)

        # 2. Whole-room VLM wall box gets decomposed into 4 thin strips + duplicate removed
        giant_wall = normalize_vlm_detection(
            {"class_id": 3, "class_name": "Wall", "subtype": "Exterior", "bbox_norm_1000": [100, 100, 500, 500], "confidence": 0.9}
        )
        dup_wall = normalize_vlm_detection(
            {"class_id": 3, "class_name": "Wall", "subtype": "Exterior", "bbox_norm_1000": [100, 100, 500, 500], "confidence": 0.85}
        )
        sanitized = sanitize_vlm_detections([giant_wall, dup_wall])
        self.assertEqual(len(sanitized), 4)
        for s in sanitized:
            bx = s["bbox_xyxy_norm"]
            self.assertLessEqual(min(bx[2] - bx[0], bx[3] - bx[1]), 0.02)

        # 3. Broken-YOLO noise guard suppresses low-conf YOLO false positives when YOLO has 0 Walls
        noisy_yolo = parse_yolo_seg_lines(
            ["1 0.70 0.70 0.75 0.70 0.75 0.75 0.70 0.75"],
            confidences=[0.22],
        )
        fused = fuse_detections(noisy_yolo, [giant_wall])
        self.assertTrue(fused["yolo_unreliable_guard_triggered"])
        self.assertEqual(fused["suppressed_yolo_noise"], 1)
        self.assertEqual(fused["class_counts"].get("Wall"), 4)

        # 4. Structured 4-section BIM report
        rep = build_bim_hierarchy_report(
            "birla_test",
            fused,
            vlm_meta={"provider": "gemini_free", "model": "gemini-3-flash-preview", "spaces": [{"name": "Living", "dimensions_text": "10'0\" x 12'0\""}]},
            scale_info=est,
        )
        self.assertEqual(rep["spatial_hierarchy"]["space_count"], 1)
        self.assertEqual(len(rep["core_structural"]), 4)


if __name__ == "__main__":
    unittest.main()
