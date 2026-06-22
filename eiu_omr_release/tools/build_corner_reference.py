#!/usr/bin/env python3
"""Build a normalized registration-corner reference model from successful OMR JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

CORNER_ORDER = ("top_left", "top_right", "bottom_right", "bottom_left")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Calculate the mean normalized registration-mark shape from previously "
            "processed pages. Inferred corners are excluded by default."
        )
    )
    p.add_argument("--json-dir", required=True, help="Directory containing per-page OMR JSON files.")
    p.add_argument("--config", help="Template config to update when --update-config is used.")
    p.add_argument("--update-config", action="store_true", help="Write the calculated model into --config.")
    p.add_argument("--include-inferred", action="store_true", help="Allow inferred corners in the reference samples.")
    return p


def load_samples(json_dir: Path, include_inferred: bool) -> tuple[np.ndarray, list[list[float]], list[str]]:
    samples: list[list[list[float]]] = []
    sizes: list[list[float]] = []
    sources: list[str] = []
    for path in sorted(json_dir.glob("*.json")):
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if data.get("overall_status") == "rejected":
            continue
        processing = data.get("processing") or {}
        original = processing.get("original_image_size") or {}
        width = float(original.get("width") or 0)
        height = float(original.get("height") or 0)
        marks = (data.get("alignment") or {}).get("registration_marks") or {}
        if width <= 0 or height <= 0 or any(name not in marks for name in CORNER_ORDER):
            continue
        if not include_inferred and any(bool(marks[name].get("inferred")) for name in CORNER_ORDER):
            continue

        points: list[list[float]] = []
        page_sizes: list[list[float]] = []
        valid = True
        for name in CORNER_ORDER:
            center = marks[name].get("center")
            bbox = marks[name].get("bounding_box") or {}
            if not center or len(center) != 2:
                valid = False
                break
            points.append([float(center[0]) / width, float(center[1]) / height])
            page_sizes.append([
                float(bbox.get("width") or 0) * 1191.0 / width,
                float(bbox.get("height") or 0) * 1684.0 / height,
            ])
        if not valid:
            continue
        samples.append(points)
        sizes.extend(page_sizes)
        sources.append(Path(str(data.get("source_file") or path.stem)).name)

    if len(samples) < 2:
        raise SystemExit("At least two valid, non-inferred page JSON files are required.")
    return np.asarray(samples, dtype=np.float64), sizes, sources


def main() -> int:
    args = parser().parse_args()
    json_dir = Path(args.json_dir).expanduser().resolve()
    samples, sizes, sources = load_samples(json_dir, args.include_inferred)
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    size_array = np.asarray(sizes, dtype=np.float64)
    median_size = np.median(size_array, axis=0)

    model = {
        "source": "mean geometry calculated from " + ", ".join(sources),
        "sample_count": int(samples.shape[0]),
        "reference_image_size": {"width": 1191, "height": 1684},
        "normalized_centers": {
            name: [round(float(mean[i, 0]), 8), round(float(mean[i, 1]), 8)]
            for i, name in enumerate(CORNER_ORDER)
        },
        "normalized_standard_deviation": {
            name: [round(float(std[i, 0]), 8), round(float(std[i, 1]), 8)]
            for i, name in enumerate(CORNER_ORDER)
        },
        "reference_mark_size": [
            max(1, int(round(float(median_size[0])))),
            max(1, int(round(float(median_size[1])))),
        ],
    }

    print(json.dumps(model, indent=2, ensure_ascii=False))
    if args.update_config:
        if not args.config:
            raise SystemExit("--config is required with --update-config")
        config_path = Path(args.config).expanduser().resolve()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["corner_reference_model"] = model
        for name in CORNER_ORDER:
            config["registration_search"][name]["expected"] = model["normalized_centers"][name]
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Updated: {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
