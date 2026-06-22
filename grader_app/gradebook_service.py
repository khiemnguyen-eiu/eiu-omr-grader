from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .grading_service import summary_rows
from .models import GradeResult, Gradebook, RosterCandidate, normalize_candidate_number, normalize_student_id
from .roster_service import roster_map

STUDENT_ID_CANDIDATES = (
    "student_id",
    "student id",
    "id number",
    "idnumber",
    "irn",
    "student number",
    "student no",
    "mssv",
)

GRADEBOOK_RESULT_COLUMNS = ("ID number", "First name", "Last name")


def load_gradebook(path: Path, sheet_name: str | int | None = 0) -> Gradebook:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return load_gradebook_excel(path, sheet_name=sheet_name)
    if suffix == ".csv":
        return load_gradebook_csv(path)
    raise ValueError(f"Unsupported gradebook file type: {path.suffix}. Use .xlsx or .csv.")


def load_gradebook_csv(path: Path) -> Gradebook:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [_clean_row(row) for row in csv.DictReader(handle)]
    rows = [row for row in rows if any(row.values())]
    return Gradebook(rows=rows, source=str(path), student_id_column=infer_student_id_column(rows))


def load_gradebook_excel(path: Path, sheet_name: str | int | None = 0) -> Gradebook:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required to read Excel gradebooks.") from exc

    try:
        frame = pd.read_excel(path, sheet_name=sheet_name, dtype=str)
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to read .xlsx gradebooks. Install requirements-grader.txt.") from exc

    if isinstance(frame, dict):
        first_sheet = next(iter(frame.values()), None)
        frame = first_sheet if first_sheet is not None else pd.DataFrame()
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    frame = frame.fillna("")
    rows = [_clean_row(row) for row in frame.to_dict("records")]
    return Gradebook(rows=rows, source=str(path), student_id_column=infer_student_id_column(rows))


def combined_grade_rows(
    results: list[GradeResult],
    roster: list[RosterCandidate],
    gradebook: Gradebook | None = None,
) -> list[dict[str, object]]:
    enriched = enriched_summary_rows(results, roster)
    if not gradebook or not gradebook.rows:
        return enriched

    result_by_student = {
        normalize_student_id(str(row.get("student_id") or "")): row
        for row in enriched
        if normalize_student_id(str(row.get("student_id") or ""))
    }
    used_student_keys: set[str] = set()
    combined: list[dict[str, object]] = []
    id_column = gradebook.student_id_column

    for gradebook_row in gradebook.rows:
        student_key = normalize_student_id(gradebook_row.get(id_column or ""))
        grade_row = result_by_student.get(student_key)
        if grade_row:
            used_student_keys.add(student_key)
        combined.append(_merge_gradebook_row(gradebook_row, grade_row, matched=grade_row is not None))

    for grade_row in enriched:
        student_key = normalize_student_id(str(grade_row.get("student_id") or ""))
        if student_key and student_key in used_student_keys:
            continue
        combined.append(_merge_gradebook_row({}, grade_row, matched=False))

    return combined


def enriched_summary_rows(
    results: list[GradeResult],
    roster: list[RosterCandidate],
) -> list[dict[str, object]]:
    candidates_by_number = roster_map(roster)
    rows: list[dict[str, object]] = []
    for result, row in zip(results, summary_rows(results)):
        candidate = candidates_by_number.get(normalize_candidate_number(result.candidate_number))
        rows.append(
            {
                **row,
                "student_id": candidate.student_id if candidate else "",
                "full_name": candidate.full_name if candidate else "",
                "last_name": candidate.last_name if candidate else "",
                "first_name": candidate.first_name if candidate else "",
                "roster_matched": bool(candidate),
                "roster_review": "; ".join(candidate.review_reasons) if candidate else "missing roster match",
            }
        )
    return rows


def infer_student_id_column(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None
    columns = list(rows[0].keys())
    normalized = {_normalize_header(column): column for column in columns}
    for candidate in STUDENT_ID_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    for column in columns:
        values = [str(row.get(column) or "").strip() for row in rows[:25]]
        digit_like = [value for value in values if value.isdigit() and len(value) >= 6]
        if digit_like and len(digit_like) >= max(1, len([value for value in values if value]) // 2):
            return column
    return None


def _merge_gradebook_row(
    gradebook_row: dict[str, Any],
    grade_row: dict[str, object] | None,
    matched: bool,
) -> dict[str, object]:
    combined: dict[str, object] = _gradebook_identity_fields(gradebook_row)
    if not grade_row:
        return {
            **combined,
            "gradebook_matched": matched,
            "omr_document_id": "",
            "omr_candidate_number": "",
            "omr_exam_code": "",
            "omr_student_id": "",
            "roster_full_name": "",
            "omr_score": "",
            "omr_total": "",
            "omr_percentage": "",
            "omr_status": "missing_grade",
            "omr_flags": "no OMR grade matched",
        }
    return {
        **combined,
        "gradebook_matched": matched,
        "omr_document_id": grade_row.get("document_id", ""),
        "omr_candidate_number": grade_row.get("candidate_number", ""),
        "omr_exam_code": grade_row.get("exam_code", ""),
        "omr_student_id": grade_row.get("student_id", ""),
        "roster_full_name": grade_row.get("full_name", ""),
        "roster_matched": grade_row.get("roster_matched", ""),
        "roster_review": grade_row.get("roster_review", ""),
        "omr_score": grade_row.get("score", ""),
        "omr_total": grade_row.get("total", ""),
        "omr_percentage": grade_row.get("percentage", ""),
        "omr_status": grade_row.get("status", ""),
        "omr_flags": grade_row.get("flags", ""),
    }


def _clean_row(row: dict[Any, Any]) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for key, value in row.items():
        if key is None:
            continue
        header = str(key).strip()
        if not header:
            continue
        cleaned[header] = "" if value is None else str(value).strip()
    return cleaned


def _normalize_header(value: str) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def _gradebook_identity_fields(row: dict[str, Any]) -> dict[str, object]:
    if not row:
        return {column: "" for column in GRADEBOOK_RESULT_COLUMNS}
    columns_by_normalized = {_normalize_header(column): column for column in row}
    return {
        output_column: row.get(columns_by_normalized.get(_normalize_header(output_column), output_column), "")
        for output_column in GRADEBOOK_RESULT_COLUMNS
    }
