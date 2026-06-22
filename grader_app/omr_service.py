from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

from .models import StudentSheet

ROOT = Path(__file__).resolve().parents[1]
OMR_ROOT = ROOT / "eiu_omr_release"
DEFAULT_TEMPLATE = OMR_ROOT / "config" / "eiu_100q_template.json"


def _ensure_omr_imports() -> None:
    path = str(OMR_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


def run_omr(
    image_input: Path,
    output_dir: Path,
    config_path: Path = DEFAULT_TEMPLATE,
    recursive: bool = False,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
    mark_score_threshold: float | None = 0.2,
    accept_inferred_corners: bool = False,
) -> dict[str, Any]:
    _ensure_omr_imports()
    from omr_system.core import OMRProcessor

    processor = OMRProcessor(
        str(config_path),
        mark_score_threshold=mark_score_threshold,
        accept_inferred_corners=accept_inferred_corners,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return processor.process_path(
        str(image_input),
        str(output_dir),
        recursive=recursive,
        progress_callback=progress_callback,
    )


def load_students(output_dir: Path) -> list[StudentSheet]:
    json_dir = output_dir / "json"
    if not json_dir.is_dir():
        return []
    paths = sorted(path for path in json_dir.glob("*.json") if not path.name.endswith(".original.json"))
    students = []
    for path in paths:
        try:
            students.append(StudentSheet.from_omr_json(path))
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return students


def load_summary(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "process_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def detected_exam_codes(students: list[StudentSheet]) -> list[str]:
    codes = {student.exam_code for student in students if student.exam_code and "?" not in student.exam_code}
    return sorted(codes)

