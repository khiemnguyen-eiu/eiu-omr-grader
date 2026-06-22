#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from omr_system.core import OMRProcessingError, OMRProcessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract candidate number, exam code, and 100 OMR answers from EIU answer sheets. "
            "The CLI prints progress and writes aligned images, overlays, JSON, CSV, and summaries."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to one image or a directory containing images.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Directory where images, JSON, CSV, and batch summaries will be written.",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config" / "eiu_100q_template.json"),
        help="Path to the OMR template JSON configuration.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories when --input is a directory.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-image details; still print the final summary.",
    )
    parser.add_argument(
        "--json-console",
        action="store_true",
        help="Print the final batch summary as JSON after the human-readable output.",
    )
    parser.add_argument(
        "--mark-score-threshold",
        type=float,
        default=None,
        metavar="0..1",
        help=(
            "Minimum score for accepting a detected registration-mark candidate. "
            "Lower values accept weaker or fragmented marks. The template default is used when omitted."
        ),
    )
    parser.add_argument(
        "--disable-corner-inference",
        action="store_true",
        help="Reject a page instead of estimating missing corners from the learned reference shape.",
    )
    parser.add_argument(
        "--minimum-detected-corners",
        type=int,
        choices=(2, 3, 4),
        default=None,
        help="Minimum number of real detected corners required before missing corners may be inferred.",
    )
    parser.add_argument(
        "--accept-inferred-corners",
        action="store_true",
        help=(
            "Allow pages using inferred corners to be accepted when all OMR fields are valid. "
            "Without this flag they are processed but marked needs_review."
        ),
    )
    return parser


class ConsoleReporter:
    def __init__(self, quiet: bool = False) -> None:
        self.quiet = quiet

    @staticmethod
    def _fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    def __call__(self, event: str, payload: Mapping[str, Any]) -> None:
        if event == "batch_start":
            print("=" * 72)
            print("EIU OMR PROCESSOR")
            print("=" * 72)
            print(f"Template : {payload.get('template_id')}")
            print(f"Input    : {payload.get('input')}")
            print(f"Output   : {payload.get('output')}")
            print(f"Images   : {payload.get('image_count')}")
            print(f"Recursive: {payload.get('recursive')}")
            print(f"Mark score threshold : {self._fmt(payload.get('mark_score_threshold'), 3)}")
            print(f"Corner inference     : {payload.get('allow_corner_inference')}")
            print(f"Minimum real corners : {payload.get('minimum_detected_corners')}")
            print(f"Accept inferred      : {payload.get('accept_inferred_corners')}")
            print("-" * 72)
            return

        if event == "image_start":
            if not self.quiet:
                print(f"[{payload.get('index')}/{payload.get('total')}] Processing {payload.get('name')} ...", flush=True)
            return

        if event == "image_done":
            result = payload.get("result") or {}
            status = str(result.get("overall_status", "unknown")).upper()
            if self.quiet and status != "REJECTED":
                return
            if status == "REJECTED":
                print(f"    STATUS     : REJECTED")
                print(f"    ERROR      : {result.get('error', 'Unknown error')}")
                print(f"    TIME       : {self._fmt(payload.get('elapsed_seconds'))} s")
                print("-" * 72)
                return

            alignment = result.get("alignment") or {}
            correction = alignment.get("correction") or {}
            marks = alignment.get("registration_marks") or {}
            summary = result.get("summary") or {}
            candidate = result.get("candidate_number") or {}
            exam = result.get("exam_code") or {}
            artifacts = result.get("artifacts") or {}

            print(f"    STATUS     : {status}")
            print(
                f"    ID / EXAM  : {candidate.get('display_value', '?')} / "
                f"{exam.get('display_value', '?')}"
            )
            print(
                "    ANSWERS    : "
                f"single={summary.get('single_answer_count', 0)}, "
                f"blank={summary.get('blank_count', 0)}, "
                f"multiple={summary.get('multiple_mark_count', 0)}, "
                f"uncertain={summary.get('uncertain_count', 0)}"
            )
            print(
                "    INK        : "
                f"dark/pencil={summary.get('dark_mark_count', 0)}, "
                f"blue={summary.get('blue_mark_count', 0)}"
            )
            print(
                "    ALIGNMENT  : "
                f"confidence={self._fmt(alignment.get('confidence'), 4)}, "
                f"source rotation={self._fmt(correction.get('source_rotation_degrees'), 4)} deg, "
                f"applied={self._fmt(correction.get('applied_rotation_degrees'), 4)} deg, centered=yes"
            )
            print(
                "    CORNER USE : "
                f"detected={alignment.get('detected_corner_count', 0)}, "
                f"inferred={alignment.get('inferred_corner_count', 0)}, "
                f"threshold={self._fmt(alignment.get('mark_score_threshold'), 3)}"
            )
            if not self.quiet:
                centers = []
                for key in ("top_left", "top_right", "bottom_right", "bottom_left"):
                    mark = marks.get(key) or {}
                    center = mark.get("center")
                    source = "inferred" if mark.get("inferred") else "detected"
                    centers.append(f"{key}={center} ({source})")
                print("    CORNERS    : " + ", ".join(centers))
                print(f"    ALIGNED    : {artifacts.get('aligned_image')}")
                print(f"    OVERLAY    : {artifacts.get('overlay_image')}")
                print(f"    JSON       : {artifacts.get('json')}")
                print(f"    CSV        : {artifacts.get('csv')}")
            print(f"    TIME       : {self._fmt(payload.get('elapsed_seconds'))} s")
            print("-" * 72)
            return

        if event == "batch_done":
            print("BATCH COMPLETE")
            print(f"Total        : {payload.get('total_images', 0)}")
            print(f"Accepted     : {payload.get('accepted', 0)}")
            print(f"Needs review : {payload.get('needs_review', 0)}")
            print(f"Rejected     : {payload.get('rejected', 0)}")
            print(f"Inference pages: {payload.get('pages_using_corner_inference', 0)}")
            print(f"Inferred corners: {payload.get('total_inferred_corners', 0)}")
            print(f"Dark marks   : {payload.get('total_dark_answer_marks', 0)}")
            print(f"Blue marks   : {payload.get('total_blue_answer_marks', 0)}")
            print(f"Elapsed      : {self._fmt(payload.get('elapsed_seconds'))} s")
            artifacts = payload.get("artifacts") or {}
            print(f"All CSV      : {artifacts.get('all_results_csv')}")
            print(f"Summary JSON : {artifacts.get('summary_json')}")
            print(f"Summary CSV  : {artifacts.get('summary_csv')}")
            print(f"Summary MD   : {artifacts.get('summary_markdown')}")
            print("=" * 72)


def main() -> int:
    args = build_parser().parse_args()
    reporter = ConsoleReporter(quiet=args.quiet)
    try:
        processor = OMRProcessor(
            args.config,
            mark_score_threshold=args.mark_score_threshold,
            allow_corner_inference=not args.disable_corner_inference,
            minimum_detected_corners=args.minimum_detected_corners,
            accept_inferred_corners=args.accept_inferred_corners,
        )
        summary = processor.process_path(
            args.input,
            args.output,
            recursive=args.recursive,
            progress_callback=reporter,
        )
    except (OMRProcessingError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"OMR processing failed: {exc}", file=sys.stderr)
        return 2

    if args.json_console:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("rejected", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
