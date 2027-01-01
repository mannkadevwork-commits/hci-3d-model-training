"""MCP JSON-RPC 2.0 contract, RBAC, path-guard, and semantic/scale calibration tests."""
from __future__ import annotations

import base64
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from logic.job_store import JobStore
from logic.room_text_mapper import classify_room_label, parse_dimension_to_meters
from mcp_servers.common import AuthContext, AuthError, MCPToolError, resolve_auth_context_from_token
from mcp_servers.geometry_ifc_server import create_geometry_ifc_mcp_server
from mcp_servers.mlops_server import create_mlops_mcp_server
from mcp_servers.qa_server import create_qa_mcp_server
from mcp_servers.semantic_server import create_semantic_mcp_server
from mcp_servers.vision_server import create_vision_mcp_server


def _minimal_png_bytes(width: int = 1000, height: int = 800) -> bytes:
    """Create a minimal valid PNG header with given dimensions (no cv2/PIL needed)."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend = struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    return sig + ihdr + iend


class TestMcpContracts(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ds = Path(self._tmp.name) / "gdrive_dataset"
        self.store = JobStore.for_dataset(self.ds)
        self.vision = create_vision_mcp_server(self.ds)
        self.semantic = create_semantic_mcp_server(self.ds)
        self.geometry = create_geometry_ifc_mcp_server(self.ds)
        self.qa = create_qa_mcp_server(self.ds, job_store=self.store)
        self.mlops = create_mlops_mcp_server(
            self.ds,
            job_store=self.store,
            active_model_path=Path(self._tmp.name) / "best_hci21.pt",
            production_model_path=Path(self._tmp.name) / "best_gdrive.pt",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_all_five_servers_initialize_and_list_tools(self):
        for srv in (self.vision, self.semantic, self.geometry, self.qa, self.mlops):
            init = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
            self.assertEqual(init["result"]["serverInfo"]["name"], srv.name)
            listed = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tools = listed["result"]["tools"]
            self.assertGreaterEqual(len(tools), 2, f"{srv.name} should expose at least 2 tools")
            res_list = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
            self.assertGreaterEqual(len(res_list["result"]["resources"]), 1)

    def test_path_traversal_rejected_across_servers(self):
        for bad in ("../etc/passwd", "foo/bar", "plan.ifc", "plan name"):
            with self.assertRaises(MCPToolError) as ctx:
                self.qa.call_tool("validate_labels_gate", {"basename": bad})
            self.assertEqual(ctx.exception.code, "invalid_basename")

            resp = self.geometry.handle_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "get_ifc_diagnostics", "arguments": {"basename": bad}},
                }
            )
            self.assertTrue(resp["result"]["isError"])

    def test_rbac_scope_enforcement(self):
        readonly_qa = AuthContext(principal="qa_only", scopes=frozenset({"qa:read"}))
        with self.assertRaises(AuthError):
            self.mlops.call_tool(
                "record_human_correction",
                {"basename": "plan_01"},
                auth=readonly_qa,
            )

        # Env token map test
        old = os.environ.get("HCI21_MCP_AUTH_TOKENS")
        os.environ["HCI21_MCP_AUTH_TOKENS"] = json.dumps({"tok_qa": ["qa:read"]})
        try:
            ctx = resolve_auth_context_from_token("tok_qa")
            self.assertTrue(ctx.has_scope("qa:read"))
            self.assertFalse(ctx.has_scope("mlops:promote"))
            with self.assertRaises(AuthError):
                resolve_auth_context_from_token("wrong_token")
        finally:
            if old is None:
                os.environ.pop("HCI21_MCP_AUTH_TOKENS", None)
            else:
                os.environ["HCI21_MCP_AUTH_TOKENS"] = old

    def test_vision_ingest_and_semantic_scale_and_psets(self):
        b64 = base64.b64encode(_minimal_png_bytes(1000, 800)).decode("ascii")
        ing = self.vision.call_tool(
            "ingest_floorplan",
            {"filename": "apt_plan.png", "image_base64": b64, "unique": False},
        )
        self.assertTrue(ing["ok"])
        basename = ing["basename"]
        self.assertEqual(basename, "apt_plan")

        # Write a synthetic YOLO-seg label with 1 Wall (3) + 1 Door (2, width=90px on 1000px image => 0.01 m/px)
        lbl = self.ds / "labels" / "train" / f"{basename}.txt"
        lbl.write_text(
            "3 0.1 0.1 0.9 0.1 0.9 0.12 0.1 0.12\n"
            "2 0.40 0.10 0.49 0.10 0.49 0.12 0.40 0.12\n",
            encoding="utf-8",
        )

        # Pre-IFC label gate should pass via JSON-RPC
        gate_rpc = self.qa.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "validate_labels_gate", "arguments": {"basename": basename}},
            }
        )
        self.assertFalse(gate_rpc["result"]["isError"])
        self.assertTrue(gate_rpc["result"]["structuredContent"]["passed"])

        # Door-prior scale calibration (0.90m / 90px = 0.01 m/px)
        scale_door = self.semantic.call_tool("calibrate_scale_auto", {"basename": basename})
        self.assertEqual(scale_door["source"], "door_prior")
        self.assertAlmostEqual(scale_door["meters_per_pixel"], 0.01, places=4)

        # Dimension OCR scale calibration (3600 mm over 180 px = 0.02 m/px)
        scale_dim = self.semantic.call_tool(
            "calibrate_scale_auto",
            {
                "basename": basename,
                "annotations": [
                    {"text": "Master Bedroom", "bbox_px": [100, 100, 300, 250]},
                    {"text": "3600 mm", "span_px": 180.0},
                ],
            },
        )
        self.assertEqual(scale_dim["source"], "dimension_ocr")
        self.assertAlmostEqual(scale_dim["meters_per_pixel"], 0.02, places=4)

        # Room Uniclass mapping + Pset validation
        mapped = self.semantic.call_tool(
            "map_rooms_and_dimensions",
            {
                "basename": basename,
                "annotations": [
                    {"text": "Master Bedroom"},
                    {"text": "Kitchen"},
                    {"text": "12'-6\""},
                ],
            },
        )
        self.assertEqual(len(mapped["rooms"]), 2)
        self.assertIn("SL_25_15_30", mapped["rooms"][0]["subtype"])
        self.assertAlmostEqual(mapped["dimensions"][0]["meters"], 3.81, places=2)

        pset = self.semantic.call_tool(
            "populate_ifc_psets",
            {
                "basename": basename,
                "cls_name": "Room",
                "idx": 1,
                "subtype": mapped["rooms"][0]["subtype"],
                "psets": {"Pset_SpaceCommon": {"OccupancyType": "BEDROOM", "Height": 2.9}},
            },
        )
        self.assertTrue(pset["ok"])
        self.assertEqual(pset["ifc_class"], "IfcSpace")

        # Resource read via MCP URI
        res_scale = self.semantic.read_resource(f"hci://scale/{basename}")
        self.assertIn("0.02", res_scale["text"])

    def test_dimension_and_room_parsers(self):
        self.assertAlmostEqual(parse_dimension_to_meters("4500 mm"), 4.5, places=3)
        self.assertAlmostEqual(parse_dimension_to_meters("320 cm"), 3.2, places=3)
        self.assertAlmostEqual(parse_dimension_to_meters("4.25 m"), 4.25, places=3)
        self.assertAlmostEqual(parse_dimension_to_meters("10' 0\""), 3.048, places=3)
        self.assertEqual(classify_room_label("Powder Room")["occupancy_type"], "TOILET")
        self.assertEqual(classify_room_label("Dining")["occupancy_type"], "DINING")


if __name__ == "__main__":
    unittest.main()
