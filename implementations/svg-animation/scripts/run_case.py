#!/usr/bin/env python3
"""
SVG Keyframe Generation Pipeline — Main runner.

Usage:
    python scripts/run_case.py --model qwen --case B1
    python scripts/run_case.py --model qwen --all_cases
    python scripts/run_case.py --model qwen --case B1 --load_in_4bit
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loader import load_model, generate_response
from scripts.utils_svg import (
    extract_keyframes,
    sanitize_svg,
    check_structure_consistency,
    reorder_elements,
    render_svg_to_png,
    compute_element_info,
    generate_delta_user_prompt,
    generate_preview_svg,
    _get_element_ids,
)


# ── Server safety constants ──
SAFE_BASE = "/mnt/8TB_1/jiu/"
DEFAULT_CACHE = "/mnt/8TB_1/jiu/hf_cache"


def load_prompts():
    """Load system/user prompt templates from prompts/ directory."""
    kf_path = PROJECT_ROOT / "prompts" / "keyframe_prompt.txt"
    delta_path = PROJECT_ROOT / "prompts" / "delta_prompt.txt"

    kf_text = kf_path.read_text(encoding="utf-8")
    delta_text = delta_path.read_text(encoding="utf-8")

    def parse_prompt(text):
        parts = {}
        current = None
        lines = []
        for line in text.split("\n"):
            if line.strip() == "[SYSTEM]":
                if current:
                    parts[current] = "\n".join(lines).strip()
                current = "system"
                lines = []
            elif line.strip() == "[USER]":
                if current:
                    parts[current] = "\n".join(lines).strip()
                current = "user"
                lines = []
            else:
                lines.append(line)
        if current:
            parts[current] = "\n".join(lines).strip()
        return parts

    return parse_prompt(kf_text), parse_prompt(delta_text)


def load_cases():
    """Load Group B cases from JSON."""
    cases_path = PROJECT_ROOT / "cases" / "groupB_cases.json"
    with open(cases_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_single_case(
    case: dict,
    model,
    tokenizer,
    kf_prompts: dict,
    delta_prompts: dict,
    output_dir: Path,
    max_retries: int = 1,
) -> dict:
    """Run the full pipeline for a single case.

    Returns report dict.
    """
    case_id = case["id"]
    prompt_text = case["prompt_text"]
    case_dir = output_dir / f"case_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "case_id": case_id,
        "case_name": case["name"],
        "svg_extract_ok": False,
        "struct_ok": False,
        "render_ok": False,
        "num_paths": 0,
        "delta_coverage": 0.0,
        "morph_ratio": 0.0,
        "retries_used": 0,
        "notes": "",
    }

    for attempt in range(1 + max_retries):
        if attempt > 0:
            report["retries_used"] = attempt
            print(f"  [retry {attempt}/{max_retries}] for case {case_id}")

        # ── Step 1: Generate keyframes (Qwen call 1) ──
        print(f"  [1/6] Generating keyframes for {case_id}...")
        system_prompt = kf_prompts["system"]
        user_prompt = kf_prompts["user"].replace("{PROMPT_TEXT}", prompt_text)

        raw_output = generate_response(
            model, tokenizer, system_prompt, user_prompt,
            max_new_tokens=12000, temperature=0.7, top_p=0.9,
        )

        # Save raw output
        raw_path = case_dir / "raw_model_output.txt"
        raw_path.write_text(raw_output, encoding="utf-8")
        print(f"    Saved raw output ({len(raw_output)} chars)")

        # ── Step 2: Gate A — Extract SVGs ──
        print(f"  [2/6] Gate A: Extracting SVGs...")
        try:
            svgs = extract_keyframes(raw_output)
            report["svg_extract_ok"] = True
            print(f"    Gate A PASS: extracted {len(svgs)} SVGs")
        except ValueError as e:
            report["notes"] = str(e)
            print(f"    Gate A FAIL: {e}")
            if attempt < max_retries:
                continue
            break

        # Sanitize
        svgs = [sanitize_svg(s) for s in svgs]

        # Save SVGs
        for i, svg in enumerate(svgs):
            svg_path = case_dir / f"kf{i}.svg"
            svg_path.write_text(svg, encoding="utf-8")

        # ── Step 3: Gate B — Structure consistency ──
        print(f"  [3/6] Gate B: Checking structure consistency...")
        struct_ok, struct_msg = check_structure_consistency(svgs)
        report["struct_ok"] = struct_ok
        print(f"    Gate B {'PASS' if struct_ok else 'FAIL'}: {struct_msg}")

        if not struct_ok:
            report["notes"] = struct_msg
            if attempt < max_retries:
                continue
            break

        # Reorder if needed
        if "order differs" in struct_msg:
            print(f"    Reordering kf1/kf2 to match kf0...")
            svgs[1] = reorder_elements(svgs[1], svgs[0])
            svgs[2] = reorder_elements(svgs[2], svgs[0])
            for i in [1, 2]:
                svg_path = case_dir / f"kf{i}.svg"
                svg_path.write_text(svgs[i], encoding="utf-8")

        # Count paths
        path_ids = _get_element_ids(svgs[0], "path")
        report["num_paths"] = len(path_ids)

        # ── Step 4: Gate C — Render PNGs ──
        print(f"  [4/6] Gate C: Rendering PNGs...")
        render_results = []
        for i in range(3):
            svg_path = str(case_dir / f"kf{i}.svg")
            png_path = str(case_dir / f"kf{i}.png")
            ok = render_svg_to_png(svg_path, png_path)
            render_results.append(ok)

        report["render_ok"] = all(render_results)
        print(f"    Gate C {'PASS' if report['render_ok'] else 'FAIL'}: "
              f"{render_results}")

        if not report["render_ok"]:
            report["notes"] = "PNG render failed for some keyframes"
            if attempt < max_retries:
                continue
            break

        # ── Step 5: Generate delta.json (Qwen call 2) ──
        print(f"  [5/6] Generating delta analysis...")
        kf_infos = [compute_element_info(s) for s in svgs]
        element_data = generate_delta_user_prompt(prompt_text, kf_infos)

        delta_system = delta_prompts["system"]
        delta_user = delta_prompts["user"].replace(
            "{PROMPT_TEXT}", prompt_text
        ).replace("{ELEMENT_DATA}", element_data
        ).replace("{{", "{").replace("}}", "}")

        delta_raw = generate_response(
            model, tokenizer, delta_system, delta_user,
            max_new_tokens=8192, temperature=0.3, top_p=0.9,
        )

        # Try to parse JSON from delta response
        try:
            # Strip potential markdown fences
            delta_clean = delta_raw.strip()
            if delta_clean.startswith("```"):
                delta_clean = re.sub(r'^```(?:json)?\s*', '', delta_clean)
                delta_clean = re.sub(r'\s*```$', '', delta_clean)

            # Find the JSON object
            json_match = re.search(r'\{[\s\S]*\}', delta_clean)
            if json_match:
                delta_json = json.loads(json_match.group())
            else:
                delta_json = json.loads(delta_clean)

            delta_path = case_dir / "delta.json"
            with open(delta_path, "w", encoding="utf-8") as f:
                json.dump(delta_json, f, indent=2)

            # Compute delta coverage
            deltas = delta_json.get("deltas", [])
            if deltas:
                non_none = sum(1 for d in deltas if d.get("type") != "none")
                morph_count = sum(1 for d in deltas if d.get("type") == "morph")
                report["delta_coverage"] = round(non_none / len(deltas), 3)
                report["morph_ratio"] = round(morph_count / len(deltas), 3)

            print(f"    Delta: {len(deltas)} entries, "
                  f"coverage={report['delta_coverage']}, "
                  f"morph_ratio={report['morph_ratio']}")

        except (json.JSONDecodeError, Exception) as e:
            print(f"    Delta JSON parse failed: {e}")
            # Save raw anyway
            delta_raw_path = case_dir / "delta_raw.txt"
            delta_raw_path.write_text(delta_raw, encoding="utf-8")
            delta_json = {}
            report["notes"] += f" | Delta parse fail: {e}"

        # ── Step 6: Preview SVG (optional) ──
        print(f"  [6/6] Generating preview SVG...")
        try:
            if delta_json:
                preview = generate_preview_svg(svgs[0], delta_json)
                preview_path = case_dir / "preview.svg"
                preview_path.write_text(preview, encoding="utf-8")
                print(f"    Preview saved")
            else:
                print(f"    Preview skipped (no delta data)")
        except Exception as e:
            print(f"    Preview generation failed: {e}")

        # All gates passed — no retry needed
        break

    # Save report
    report_path = case_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="SVG Keyframe Generation Pipeline (Group B)"
    )
    parser.add_argument(
        "--model", type=str, default="qwen",
        help="Model identifier (default: qwen)"
    )
    parser.add_argument(
        "--model_name", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model name"
    )
    parser.add_argument(
        "--case", type=str, default=None,
        help="Single case id (B1-B6)"
    )
    parser.add_argument(
        "--all_cases", action="store_true",
        help="Run all 6 cases"
    )
    parser.add_argument(
        "--max_retries", type=int, default=1,
        help="Max retries per case on gate failure"
    )
    parser.add_argument(
        "--load_in_4bit", action="store_true",
        help="Use 4-bit quantization (saves VRAM)"
    )
    parser.add_argument(
        "--cache_dir", type=str, default=DEFAULT_CACHE,
        help="HuggingFace cache directory"
    )
    parser.add_argument(
        "--output_base", type=str, default=None,
        help="Base output directory (default: PROJECT_ROOT/outputs)"
    )

    args = parser.parse_args()

    if not args.case and not args.all_cases:
        parser.error("Must specify --case B1 or --all_cases")

    # Load cases and prompts
    all_cases = load_cases()
    kf_prompts, delta_prompts = load_prompts()

    # Filter cases
    if args.all_cases:
        cases_to_run = all_cases
    else:
        cases_to_run = [c for c in all_cases if c["id"] == args.case]
        if not cases_to_run:
            print(f"Case '{args.case}' not found. Available: "
                  f"{[c['id'] for c in all_cases]}")
            sys.exit(1)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_base = Path(args.output_base) if args.output_base else PROJECT_ROOT / "outputs"
    output_dir = output_base / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=" * 60)
    print(f"SVG Keyframe Pipeline — {len(cases_to_run)} case(s)")
    print(f"Model: {args.model_name}")
    print(f"Output: {output_dir}")
    print(f"4-bit: {args.load_in_4bit}")
    print(f"=" * 60)

    # Load model
    print("\n[Loading model...]")
    model, tokenizer = load_model(
        model_name=args.model_name,
        cache_dir=args.cache_dir,
        load_in_4bit=args.load_in_4bit,
    )
    print("[Model ready]\n")

    # Run cases
    all_reports = []
    for case in cases_to_run:
        print(f"\n{'─' * 50}")
        print(f"Case {case['id']}: {case['name']}")
        print(f"{'─' * 50}")
        report = run_single_case(
            case, model, tokenizer,
            kf_prompts, delta_prompts,
            output_dir, args.max_retries,
        )
        all_reports.append(report)

        # Print summary
        gates = "A" if report["svg_extract_ok"] else "a"
        gates += "B" if report["struct_ok"] else "b"
        gates += "C" if report["render_ok"] else "c"
        print(f"  Result: [{gates}] paths={report['num_paths']} "
              f"retries={report['retries_used']}")

    # Save summary
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": args.model_name,
            "timestamp": timestamp,
            "cases": all_reports,
        }, f, indent=2)

    # Print final table
    print(f"\n{'=' * 60}")
    print(f"{'Case':<6} {'Gates':<8} {'Paths':<8} {'Delta%':<8} {'Morph%':<8} {'Retry'}")
    print(f"{'-' * 60}")
    for r in all_reports:
        gates = ""
        gates += "A" if r["svg_extract_ok"] else "-"
        gates += "B" if r["struct_ok"] else "-"
        gates += "C" if r["render_ok"] else "-"
        print(f"{r['case_id']:<6} {gates:<8} {r['num_paths']:<8} "
              f"{r['delta_coverage']:<8} {r['morph_ratio']:<8} {r['retries_used']}")
    print(f"{'=' * 60}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
