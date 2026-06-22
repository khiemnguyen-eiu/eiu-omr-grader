from __future__ import annotations

import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import RosterCandidate, normalize_candidate_number

ROOT = Path(__file__).resolve().parents[1]
ROSTER_EXTRACTOR_ROOT = ROOT / "students_listing" / "exam_roster_cv_bundle" / "program"


def roster_map(candidates: list[RosterCandidate]) -> dict[str, RosterCandidate]:
    return {candidate.candidate_key: candidate for candidate in candidates if candidate.candidate_key}


def load_roster(path: Path) -> list[RosterCandidate]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_roster_json(path)
    if suffix == ".csv":
        return load_roster_csv(path)
    raise ValueError(f"Unsupported roster file type: {path.suffix}. Use result.json or candidates.csv.")


def load_roster_json(path: Path) -> list[RosterCandidate]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    records = data.get("candidates") if isinstance(data, dict) else data
    return [_candidate_from_row(row) for row in records or []]


def load_roster_csv(path: Path) -> list[RosterCandidate]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [_candidate_from_row(row) for row in csv.DictReader(handle)]


def extract_roster_file(
    source_path: Path,
    output_dir: Path,
    dpi: int = 220,
    ocr_language: str = "vie",
    save_cell_crops: bool = False,
    tesseract_cmd: str | None = None,
) -> list[RosterCandidate]:
    _ensure_roster_imports()
    if tesseract_cmd:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    from exam_extract import main as extract_main

    actual_output_dir = output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    args = [
        "--input",
        str(source_path),
        "--output",
        str(actual_output_dir),
        "--dpi",
        str(dpi),
        "--ocr-language",
        ocr_language,
        "--overwrite",
    ]
    if save_cell_crops:
        args.append("--save-cell-crops")

    try:
        exit_code = extract_main(args)
    finally:
        _close_roster_logger()
    if exit_code != 0:
        raise RuntimeError(f"Roster extraction failed with exit code {exit_code}.")
    return load_roster_json(actual_output_dir / "result.json")


def _ensure_roster_imports() -> None:
    path = str(ROSTER_EXTRACTOR_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


def _close_roster_logger() -> None:
    logger = logging.getLogger("exam_roster_cv")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def _candidate_from_row(row: dict[str, Any]) -> RosterCandidate:
    reasons = row.get("review_reasons") or []
    if isinstance(reasons, str):
        reasons = [item.strip() for item in reasons.split(";") if item.strip()]
    return RosterCandidate(
        candidate_number=str(row.get("candidate_number") or ""),
        student_id=str(row.get("irn") or row.get("student_id") or row.get("id_number") or ""),
        full_name=str(row.get("full_name") or row.get("name") or ""),
        last_name=str(row.get("last_name") or ""),
        first_name=str(row.get("first_name") or ""),
        review_required=_truthy(row.get("review_required")),
        review_reasons=list(reasons),
        raw=dict(row),
    )


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def matched_roster_count(candidate_numbers: list[str], candidates: list[RosterCandidate]) -> int:
    candidates_by_number = roster_map(candidates)
    return sum(1 for value in candidate_numbers if normalize_candidate_number(value) in candidates_by_number)
