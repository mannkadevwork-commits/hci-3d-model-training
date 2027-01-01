#!/usr/bin/env python3
"""
Canonical 17-class + 54-subtype IFC taxonomy catalog for HCI_2.1.

Single source of truth shared between:
  - "Select class" dropdown in Correct Labels (web/index.html)
  - config/classes.py (YOLO class IDs 0..16)
  - logic/ifc_properties.py (IFC4 classes & Property Sets)
  - Free AI VLM prompts (Gemini Flash Free Tier & local Qwen2.5-VL via Ollama)
"""
from __future__ import annotations

import json
from typing import Any

from config.classes import CLASS_IDS, CLASS_NAMES, ID_TO_CLASS
from logic.ifc_properties import IFC_SCHEMA

# Exact mirror of the "Select class" optgroups in HCI_2.1/web/index.html
TAXONOMY_GROUPS: list[dict[str, Any]] = [
    {
        "group": "Rooms",
        "ifc_hint": "IfcSpace",
        "entries": [
            {"class_name": "Room", "subtype": "Living Room"},
            {"class_name": "Room", "subtype": "Dining Room"},
            {"class_name": "Room", "subtype": "Drawing Room"},
            {"class_name": "Room", "subtype": "Bedroom"},
            {"class_name": "Room", "subtype": "Master Bedroom"},
            {"class_name": "Room", "subtype": "Kitchen"},
            {"class_name": "Room", "subtype": "Bathroom"},
            {"class_name": "Room", "subtype": "Toilet / WC"},
            {"class_name": "Room", "subtype": "Balcony"},
            {"class_name": "Room", "subtype": "Entry / Foyer"},
            {"class_name": "Room", "subtype": "Corridor"},
            {"class_name": "Room", "subtype": "Utility / Wash"},
            {"class_name": "Room", "subtype": "Store Room"},
            {"class_name": "Room", "subtype": "Study / Home Office"},
            {"class_name": "Room", "subtype": "Puja Room"},
            {"class_name": "Room", "subtype": "Parking / Garage"},
            {"class_name": "Room", "subtype": "Servant Room"},
            {"class_name": "Room", "subtype": "Gym"},
        ],
    },
    {
        "group": "Structure",
        "ifc_hint": "IfcWall/Slab/Column/Beam",
        "entries": [
            {"class_name": "Wall", "subtype": "Exterior"},
            {"class_name": "Wall", "subtype": "Interior"},
            {"class_name": "Wall", "subtype": "Partition"},
            {"class_name": "Slab", "subtype": "Floor Slab"},
            {"class_name": "Roof", "subtype": ""},
            {"class_name": "Column", "subtype": "RCC"},
            {"class_name": "Beam", "subtype": ""},
            {"class_name": "Railing", "subtype": ""},
            {"class_name": "CurtainWall", "subtype": ""},
            {"class_name": "Covering", "subtype": ""},
        ],
    },
    {
        "group": "Openings",
        "ifc_hint": "IfcDoor/IfcWindow",
        "entries": [
            {"class_name": "Door", "subtype": "Single Swing"},
            {"class_name": "Door", "subtype": "Double Swing"},
            {"class_name": "Door", "subtype": "Sliding"},
            {"class_name": "Door", "subtype": "Folding"},
            {"class_name": "Window", "subtype": "Sliding"},
            {"class_name": "Window", "subtype": "Casement"},
            {"class_name": "Window", "subtype": "Fixed"},
        ],
    },
    {
        "group": "Vertical",
        "ifc_hint": "IfcStair",
        "entries": [
            {"class_name": "Stair", "subtype": "Straight"},
            {"class_name": "Stair", "subtype": "L-shaped"},
            {"class_name": "Stair", "subtype": "Spiral"},
        ],
    },
    {
        "group": "Furniture",
        "ifc_hint": "IfcFurnishingElement",
        "entries": [
            {"class_name": "Furniture", "subtype": "Sofa"},
            {"class_name": "Furniture", "subtype": "Bed"},
            {"class_name": "Furniture", "subtype": "Wardrobe"},
            {"class_name": "Furniture", "subtype": "Dining Table"},
            {"class_name": "Furniture", "subtype": "TV Unit"},
            {"class_name": "Furniture", "subtype": "Cabinet"},
        ],
    },
    {
        "group": "MEP / Sanitary",
        "ifc_hint": "IfcSanitaryTerminal/LightFixture/ElectricAppliance",
        "entries": [
            {"class_name": "FlowTerminal", "subtype": "WC / Toilet"},
            {"class_name": "FlowTerminal", "subtype": "Wash Basin"},
            {"class_name": "FlowTerminal", "subtype": "Kitchen Sink"},
            {"class_name": "FlowTerminal", "subtype": "Shower"},
            {"class_name": "LightFixture", "subtype": "Ceiling Light"},
            {"class_name": "LightFixture", "subtype": "Recessed"},
            {"class_name": "ElectricAppliance", "subtype": "AC Unit"},
            {"class_name": "ElectricAppliance", "subtype": "Refrigerator"},
            {"class_name": "ElectricAppliance", "subtype": "Stove / Hob"},
            {"class_name": "EnergyConversionDevice", "subtype": ""},
        ],
    },
]

# Common architectural aliases emitted by VLMs -> canonical HCI class_name
_CLASS_ALIASES: dict[str, str] = {
    "room": "Room",
    "space": "Room",
    "ifcspace": "Room",
    "window": "Window",
    "windows": "Window",
    "ifcwindow": "Window",
    "door": "Door",
    "doors": "Door",
    "ifcdoor": "Door",
    "wall": "Wall",
    "walls": "Wall",
    "ifcwall": "Wall",
    "slab": "Slab",
    "ifcslab": "Slab",
    "roof": "Roof",
    "ifcroof": "Roof",
    "column": "Column",
    "pillar": "Column",
    "ifccolumn": "Column",
    "beam": "Beam",
    "ifcbeam": "Beam",
    "stair": "Stair",
    "stairs": "Stair",
    "staircase": "Stair",
    "ifcstair": "Stair",
    "railing": "Railing",
    "balustrade": "Railing",
    "ifcrailing": "Railing",
    "curtainwall": "CurtainWall",
    "curtain wall": "CurtainWall",
    "ifccurtainwall": "CurtainWall",
    "furniture": "Furniture",
    "furnishing": "Furniture",
    "ifcfurnishingelement": "Furniture",
    "covering": "Covering",
    "ifccovering": "Covering",
    "lightfixture": "LightFixture",
    "light fixture": "LightFixture",
    "light": "LightFixture",
    "lighting": "LightFixture",
    "ifclightfixture": "LightFixture",
    "electricappliance": "ElectricAppliance",
    "electric appliance": "ElectricAppliance",
    "appliance": "ElectricAppliance",
    "ifcelectricappliance": "ElectricAppliance",
    "flowterminal": "FlowTerminal",
    "flow terminal": "FlowTerminal",
    "plumbing": "FlowTerminal",
    "sanitary": "FlowTerminal",
    "ifcsanitaryterminal": "FlowTerminal",
    "energyconversiondevice": "EnergyConversionDevice",
    "energy device": "EnergyConversionDevice",
    "ifcenergyconversiondevice": "EnergyConversionDevice",
}

# Subtype aliases -> (class_name, canonical_subtype)
_SUBTYPE_TO_CLASS: dict[str, tuple[str, str]] = {}
for _grp in TAXONOMY_GROUPS:
    for _ent in _grp["entries"]:
        _cn = _ent["class_name"]
        _st = _ent["subtype"]
        if _st:
            _SUBTYPE_TO_CLASS[_st.lower()] = (_cn, _st)


def get_taxonomy_catalog() -> dict[str, Any]:
    """Return full structured catalog of all 17 classes and 54 Correct-Labels options."""
    classes_out: list[dict[str, Any]] = []
    total_options = 0
    subtypes_by_class: dict[str, list[str]] = {c: [] for c in CLASS_NAMES}
    for grp in TAXONOMY_GROUPS:
        for ent in grp["entries"]:
            total_options += 1
            if ent["subtype"] and ent["subtype"] not in subtypes_by_class[ent["class_name"]]:
                subtypes_by_class[ent["class_name"]].append(ent["subtype"])

    for cid, cname in enumerate(CLASS_NAMES):
        schema = IFC_SCHEMA.get(cname, {})
        classes_out.append(
            {
                "class_id": cid,
                "class_name": cname,
                "ifc_class": schema.get("ifc_class", f"Ifc{cname}"),
                "subtypes": subtypes_by_class.get(cname, []),
                "pset_names": list((schema.get("psets") or {}).keys()),
            }
        )

    return {
        "class_count": len(CLASS_NAMES),
        "option_count": total_options,
        "groups": TAXONOMY_GROUPS,
        "classes": classes_out,
    }


def resolve_class_and_subtype(
    class_name: str | None = None,
    class_id: int | None = None,
    subtype: str | None = None,
) -> tuple[int, str, str] | None:
    """Resolve noisy VLM class/subtype outputs to canonical (class_id, class_name, subtype)."""
    canon_cls: str | None = None
    canon_sub = (subtype or "").strip()

    if class_name:
        key = str(class_name).strip().lower()
        if key in _CLASS_ALIASES:
            canon_cls = _CLASS_ALIASES[key]
        elif key in _SUBTYPE_TO_CLASS:
            canon_cls, canon_sub = _SUBTYPE_TO_CLASS[key]
        elif str(class_name).strip() in CLASS_IDS:
            canon_cls = str(class_name).strip()

    if canon_cls is None and canon_sub and canon_sub.lower() in _SUBTYPE_TO_CLASS:
        canon_cls, canon_sub = _SUBTYPE_TO_CLASS[canon_sub.lower()]

    if canon_cls is None and class_id is not None:
        try:
            cid_int = int(class_id)
            if cid_int in ID_TO_CLASS:
                canon_cls = ID_TO_CLASS[cid_int]
        except (TypeError, ValueError):
            pass

    if canon_cls is None or canon_cls not in CLASS_IDS:
        return None
    return CLASS_IDS[canon_cls], canon_cls, canon_sub


def normalize_vlm_detection(raw: dict[str, Any]) -> dict[str, Any] | None:
    """
    Validate and normalize one VLM detection dict into canonical form:
      {class_id, class_name, subtype, bbox_norm: [x1, y1, x2, y2], confidence, pset_hints, label_text}
    Accepts either `bbox_norm_1000` ([ymin, xmin, ymax, xmax] in 0..1000) or `bbox_xyxy_norm` ([x1,y1,x2,y2] in 0..1).
    """
    if not isinstance(raw, dict):
        return None

    resolved = resolve_class_and_subtype(
        class_name=raw.get("class_name") or raw.get("class") or raw.get("label"),
        class_id=raw.get("class_id"),
        subtype=raw.get("subtype"),
    )
    if resolved is None:
        return None
    cid, cname, subtype = resolved

    bbox_xyxy: list[float] | None = None
    if "bbox_norm_1000" in raw and isinstance(raw["bbox_norm_1000"], (list, tuple)) and len(raw["bbox_norm_1000"]) == 4:
        ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in raw["bbox_norm_1000"]]
        bbox_xyxy = [min(xmin, xmax), min(ymin, ymax), max(xmin, xmax), max(ymin, ymax)]
    elif "bbox_xyxy_norm" in raw and isinstance(raw["bbox_xyxy_norm"], (list, tuple)) and len(raw["bbox_xyxy_norm"]) == 4:
        x1, y1, x2, y2 = [float(v) for v in raw["bbox_xyxy_norm"]]
        bbox_xyxy = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    elif "box_2d" in raw and isinstance(raw["box_2d"], (list, tuple)) and len(raw["box_2d"]) == 4:
        ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in raw["box_2d"]]
        bbox_xyxy = [min(xmin, xmax), min(ymin, ymax), max(xmin, xmax), max(ymin, ymax)]

    if bbox_xyxy is None:
        return None

    x1 = max(0.0, min(1.0, bbox_xyxy[0]))
    y1 = max(0.0, min(1.0, bbox_xyxy[1]))
    x2 = max(0.0, min(1.0, bbox_xyxy[2]))
    y2 = max(0.0, min(1.0, bbox_xyxy[3]))
    if (x2 - x1) < 0.002 or (y2 - y1) < 0.002:
        return None

    try:
        conf = float(raw.get("confidence", 0.75))
    except (TypeError, ValueError):
        conf = 0.75
    conf = max(0.0, min(1.0, conf))

    return {
        "class_id": cid,
        "class_name": cname,
        "ifc_class": IFC_SCHEMA.get(cname, {}).get("ifc_class", f"Ifc{cname}"),
        "subtype": subtype,
        "bbox_xyxy_norm": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
        "confidence": round(conf, 4),
        "pset_hints": raw.get("pset_hints") if isinstance(raw.get("pset_hints"), dict) else {},
        "label_text": str(raw.get("label_text") or "").strip(),
    }


def build_vlm_taxonomy_prompt() -> str:
    """Build compact, deterministic JSON-output system/user prompt containing all 17 classes & 54 subtypes."""
    catalog = get_taxonomy_catalog()
    lines = [
        "You are an architectural 2D floor-plan BIM analyst.",
        "Detect ALL visible architectural, structural, opening, room, furniture, and MEP/sanitary elements in the floor plan.",
        "Use ONLY the canonical IFC classes and subtypes below (matching the HCI_2.1 Correct Labels taxonomy):",
    ]
    for item in catalog["classes"]:
        subs = ", ".join(item["subtypes"]) if item["subtypes"] else "(no subtype)"
        lines.append(f"  - id={item['class_id']} class_name={item['class_name']} ({item['ifc_class']}): {subs}")

    lines.extend(
        [
            "",
            "Return STRICT JSON only (no markdown prose) with this exact structure:",
            json.dumps(
                {
                    "scale_clues": [
                        {
                            "text": "3600 mm",
                            "meters": 3.6,
                            "bbox_norm_1000": [100, 100, 120, 460],
                        }
                    ],
                    "room_texts": [
                        {"text": "Master Bedroom", "bbox_norm_1000": [200, 150, 240, 350]}
                    ],
                    "detections": [
                        {
                            "class_id": 3,
                            "class_name": "Wall",
                            "subtype": "Exterior",
                            "bbox_norm_1000": [100, 100, 125, 900],
                            "confidence": 0.92,
                            "pset_hints": {"IsExternal": True},
                        }
                    ],
                },
                indent=2,
            ),
            "Coordinates in bbox_norm_1000 MUST be [ymin, xmin, ymax, xmax] integers from 0 to 1000.",
            "Include Walls (class_id=3), Doors (2), Windows (1), Rooms (0), Furniture (11), FlowTerminal (15), ElectricAppliance (14), LightFixture (13), Stair (8), Column (6), and any other visible IFC classes.",
        ]
    )
    return "\n".join(lines)
