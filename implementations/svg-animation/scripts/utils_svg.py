"""
SVG utility functions: extraction, sanitization, validation, rendering, delta analysis.
"""

import re
import json
from lxml import etree
from pathlib import Path
from collections import OrderedDict

SVG_NS = "http://www.w3.org/2000/svg"
NSMAP = {"svg": SVG_NS}


# ──────────────────────────────────────────────
# Gate A: Extract keyframes from raw model output
# ──────────────────────────────────────────────

def extract_keyframes(raw_text: str) -> list[str]:
    """Extract exactly 3 SVG strings from model output delimited by [KEYFRAME_N].

    Returns list of 3 SVG strings, or raises ValueError if extraction fails.
    """
    # Pattern: [KEYFRAME_N] followed by <svg ...> ... </svg>
    pattern = r'\[KEYFRAME_[012]\]\s*(<svg[\s\S]*?</svg>)'
    matches = re.findall(pattern, raw_text)

    if len(matches) != 3:
        # Fallback: try to find any 3 <svg>...</svg> blocks
        fallback = re.findall(r'(<svg[\s\S]*?</svg>)', raw_text)
        if len(fallback) >= 3:
            matches = fallback[:3]
        else:
            raise ValueError(
                f"Gate A FAIL: Expected 3 SVG blocks, found {len(matches)} "
                f"(fallback found {len(fallback) if 'fallback' in dir() else 0})"
            )

    return matches


# ──────────────────────────────────────────────
# Sanitize SVG
# ──────────────────────────────────────────────

def sanitize_svg(svg_str: str) -> str:
    """Remove dangerous elements and ensure proper structure.

    - Removes <script>, <foreignObject>, external hrefs
    - Adds missing ids to path/g elements
    - Ensures viewBox and dimensions
    """
    parser = etree.XMLParser(remove_blank_text=True, recover=True)
    root = etree.fromstring(svg_str.encode("utf-8"), parser)

    # Remove dangerous elements
    for tag in ["script", "foreignObject"]:
        for el in root.iter(f"{{{SVG_NS}}}{tag}"):
            el.getparent().remove(el)
        # Also handle without namespace
        for el in root.iter(tag):
            if el.getparent() is not None:
                el.getparent().remove(el)

    # Remove external hrefs (image href="http://...")
    for el in root.iter():
        for attr in list(el.attrib):
            if "href" in attr:
                val = el.get(attr, "")
                if val.startswith("http://") or val.startswith("https://"):
                    el.attrib.pop(attr)

    # Ensure viewBox and dimensions
    if root.get("viewBox") is None and root.get("viewbox") is None:
        root.set("viewBox", "0 0 512 512")
    if root.get("width") is None:
        root.set("width", "512")
    if root.get("height") is None:
        root.set("height", "512")

    # Add missing ids
    path_counter = 0
    group_counter = 0
    for el in root.iter():
        local = etree.QName(el.tag).localname if isinstance(el.tag, str) else ""
        if local == "path" and el.get("id") is None:
            el.set("id", f"p{path_counter:03d}")
            path_counter += 1
        elif local == "g" and el.get("id") is None:
            el.set("id", f"g{group_counter:03d}")
            group_counter += 1

    return etree.tostring(root, pretty_print=True, xml_declaration=True,
                          encoding="utf-8").decode("utf-8")


# ──────────────────────────────────────────────
# Gate B: Structure consistency check
# ──────────────────────────────────────────────

def _get_element_ids(svg_str: str, tag: str) -> list[str]:
    """Get ordered list of element ids for a given tag (path, g)."""
    parser = etree.XMLParser(recover=True)
    root = etree.fromstring(svg_str.encode("utf-8"), parser)
    ids = []
    for el in root.iter():
        local = etree.QName(el.tag).localname if isinstance(el.tag, str) else ""
        if local == tag:
            eid = el.get("id", "")
            ids.append(eid)
    return ids


def check_structure_consistency(svgs: list[str]) -> tuple[bool, str]:
    """Check that all SVGs have identical path ids and g ids.

    Returns (ok, message).
    """
    path_ids = [set(_get_element_ids(s, "path")) for s in svgs]
    g_ids = [set(_get_element_ids(s, "g")) for s in svgs]

    # Check path ids
    if path_ids[0] != path_ids[1] or path_ids[0] != path_ids[2]:
        diff_01 = path_ids[0].symmetric_difference(path_ids[1])
        diff_02 = path_ids[0].symmetric_difference(path_ids[2])
        return False, (
            f"Path id mismatch. kf0 vs kf1 diff: {diff_01}, "
            f"kf0 vs kf2 diff: {diff_02}"
        )

    # Check g ids
    if g_ids[0] != g_ids[1] or g_ids[0] != g_ids[2]:
        diff_01 = g_ids[0].symmetric_difference(g_ids[1])
        diff_02 = g_ids[0].symmetric_difference(g_ids[2])
        return False, (
            f"Group id mismatch. kf0 vs kf1 diff: {diff_01}, "
            f"kf0 vs kf2 diff: {diff_02}"
        )

    # Check order
    path_order_0 = _get_element_ids(svgs[0], "path")
    path_order_1 = _get_element_ids(svgs[1], "path")
    path_order_2 = _get_element_ids(svgs[2], "path")

    order_ok = (path_order_0 == path_order_1 == path_order_2)
    if not order_ok:
        return True, "Structure ids match but order differs (will reorder)"

    return True, "Structure fully consistent"


def reorder_elements(target_svg: str, reference_svg: str) -> str:
    """Reorder path/g elements in target_svg to match reference_svg order.

    Matches elements by id, preserves attributes/content from target.
    """
    parser = etree.XMLParser(recover=True)
    ref_root = etree.fromstring(reference_svg.encode("utf-8"), parser)
    tgt_root = etree.fromstring(target_svg.encode("utf-8"), parser)

    # Build id -> element map for target
    tgt_map = {}
    for el in tgt_root.iter():
        eid = el.get("id")
        if eid:
            tgt_map[eid] = el

    # Reorder: walk reference tree, for each id'd element swap content from target
    def _sync_children(ref_parent, tgt_parent):
        """Recursively reorder tgt_parent's children to match ref_parent."""
        ref_children = list(ref_parent)
        tgt_child_map = {}
        for ch in list(tgt_parent):
            eid = ch.get("id")
            if eid:
                tgt_child_map[eid] = ch

        # Remove all children from target parent
        for ch in list(tgt_parent):
            tgt_parent.remove(ch)

        # Re-add in reference order
        for ref_ch in ref_children:
            eid = ref_ch.get("id")
            if eid and eid in tgt_child_map:
                tgt_parent.append(tgt_child_map[eid])
                _sync_children(ref_ch, tgt_child_map[eid])
            elif eid and eid in tgt_map:
                tgt_parent.append(tgt_map[eid])
            else:
                # No match by id, try to find positionally
                pass

    _sync_children(ref_root, tgt_root)

    return etree.tostring(tgt_root, pretty_print=True, xml_declaration=True,
                          encoding="utf-8").decode("utf-8")


# ──────────────────────────────────────────────
# Gate C: Render SVG to PNG
# ──────────────────────────────────────────────

def render_svg_to_png(svg_path: str, png_path: str) -> bool:
    """Render SVG file to PNG using cairosvg.

    Returns True on success, False on failure.
    """
    try:
        import cairosvg
        cairosvg.svg2png(url=svg_path, write_to=png_path,
                         output_width=512, output_height=512)
        return True
    except Exception as e:
        print(f"[render] FAIL {svg_path}: {e}")
        return False


# ──────────────────────────────────────────────
# Element info extraction (for delta prompt)
# ──────────────────────────────────────────────

def compute_element_info(svg_str: str) -> list[dict]:
    """Extract info for each path element: id, parent_g, bbox, centroid, d.

    Uses lxml for parsing. bbox is approximated from path d string coordinates.
    """
    parser = etree.XMLParser(recover=True)
    root = etree.fromstring(svg_str.encode("utf-8"), parser)

    elements = []
    for el in root.iter():
        local = etree.QName(el.tag).localname if isinstance(el.tag, str) else ""
        if local != "path":
            continue

        eid = el.get("id", "unknown")
        d = el.get("d", "")

        # Find parent g id
        parent = el.getparent()
        parent_id = ""
        while parent is not None:
            p_local = etree.QName(parent.tag).localname if isinstance(parent.tag, str) else ""
            if p_local == "g":
                parent_id = parent.get("id", "")
                break
            parent = parent.getparent()

        # Approximate bbox from coordinates in d string
        coords = re.findall(r'[-+]?\d*\.?\d+', d)
        if len(coords) >= 2:
            nums = [float(c) for c in coords]
            xs = nums[0::2]
            ys = nums[1::2]
            if xs and ys:
                bbox = [min(xs), min(ys), max(xs), max(ys)]
                centroid = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            else:
                bbox = [0, 0, 0, 0]
                centroid = [0, 0]
        else:
            bbox = [0, 0, 0, 0]
            centroid = [0, 0]

        elements.append({
            "id": eid,
            "parent_g": parent_id,
            "bbox": [round(v, 1) for v in bbox],
            "centroid": [round(v, 1) for v in centroid],
            "d": d,
        })

    return elements


def generate_delta_user_prompt(
    prompt_text: str,
    kf_infos: list[list[dict]],  # [kf0_elements, kf1_elements, kf2_elements]
) -> str:
    """Build the USER prompt for delta analysis.

    Merges element info from all 3 keyframes into a structured summary.
    """
    # Build merged element data: for each path id, show d0, d1, d2
    id_to_info = OrderedDict()
    for i, kf_els in enumerate(kf_infos):
        for el in kf_els:
            eid = el["id"]
            if eid not in id_to_info:
                id_to_info[eid] = {
                    "id": eid,
                    "parent_g": el["parent_g"],
                    "bbox_kf0": [], "bbox_kf1": [], "bbox_kf2": [],
                    "centroid_kf0": [], "centroid_kf1": [], "centroid_kf2": [],
                    "d0": "", "d1": "", "d2": "",
                }
            id_to_info[eid][f"bbox_kf{i}"] = el["bbox"]
            id_to_info[eid][f"centroid_kf{i}"] = el["centroid"]
            id_to_info[eid][f"d{i}"] = el["d"]

    # Truncate very long d strings for prompt
    for eid, info in id_to_info.items():
        for key in ["d0", "d1", "d2"]:
            if len(info[key]) > 500:
                info[key] = info[key][:500] + "...[truncated]"

    element_data = json.dumps(list(id_to_info.values()), indent=2)
    return element_data


# ──────────────────────────────────────────────
# Preview SVG generation (optional)
# ──────────────────────────────────────────────

def generate_preview_svg(kf0_svg: str, delta_json: dict) -> str:
    """Generate a single SVG+CSS file for animation preview.

    Uses CSS @keyframes for transform-type deltas.
    Morph-type deltas are skipped (limited browser support for d: path()).
    """
    parser = etree.XMLParser(recover=True)
    root = etree.fromstring(kf0_svg.encode("utf-8"), parser)

    css_rules = []
    anim_idx = 0

    deltas = delta_json.get("deltas", [])

    # Group deltas by element_id
    elem_deltas = {}
    for d in deltas:
        eid = d.get("element_id", "")
        if eid not in elem_deltas:
            elem_deltas[eid] = []
        elem_deltas[eid].append(d)

    for eid, ds in elem_deltas.items():
        # Only handle transform type
        transform_deltas = [d for d in ds if d.get("type") == "transform"]
        if not transform_deltas:
            continue

        # Build CSS keyframes from kf0->kf1->kf2 transforms
        kf0_kf1 = next((d for d in transform_deltas if d.get("between") == "kf0_kf1"), None)
        kf1_kf2 = next((d for d in transform_deltas if d.get("between") == "kf1_kf2"), None)

        keyframe_steps = ["0% { transform: translate(0px, 0px) rotate(0deg) scale(1, 1); }"]

        if kf0_kf1:
            t = kf0_kf1.get("transform", {})
            tx, ty = t.get("translate", [0, 0])
            rot = t.get("rotate_deg", 0)
            sx, sy = t.get("scale", [1, 1])
            keyframe_steps.append(
                f"50% {{ transform: translate({tx}px, {ty}px) "
                f"rotate({rot}deg) scale({sx}, {sy}); }}"
            )

            if kf1_kf2:
                t2 = kf1_kf2.get("transform", {})
                tx2 = tx + t2.get("translate", [0, 0])[0]
                ty2 = ty + t2.get("translate", [0, 0])[1]
                rot2 = rot + t2.get("rotate_deg", 0)
                s2x = sx * t2.get("scale", [1, 1])[0]
                s2y = sy * t2.get("scale", [1, 1])[1]
                keyframe_steps.append(
                    f"100% {{ transform: translate({tx2}px, {ty2}px) "
                    f"rotate({rot2}deg) scale({s2x}, {s2y}); }}"
                )

        anim_name = f"anim_{eid}"
        pivot = [0, 0]
        if kf0_kf1:
            pivot = kf0_kf1.get("transform", {}).get("pivot", [0, 0])

        css_rules.append(
            f"@keyframes {anim_name} {{\n  "
            + "\n  ".join(keyframe_steps)
            + "\n}\n"
            f"#{eid} {{\n"
            f"  transform-origin: {pivot[0]}px {pivot[1]}px;\n"
            f"  animation: {anim_name} 2s ease-in-out infinite alternate;\n"
            f"}}"
        )
        anim_idx += 1

    if css_rules:
        # Insert <style> as first child of root
        style_el = etree.SubElement(root, "style")
        style_el.text = "\n".join(css_rules)
        root.insert(0, style_el)

    return etree.tostring(root, pretty_print=True, xml_declaration=True,
                          encoding="utf-8").decode("utf-8")
