#!/usr/bin/env python3
"""Extract multiple-choice answer keys from PDF or DOCX solution files.

DOCX files are converted to PDF with LibreOffice, then both input types use the
same PDF table extraction pipeline. This is intentional: it handles answer
keys built from floating Word shapes/text boxes as well as normal Word tables.

The extractor is designed for the supplied template: one or more ruled tables
containing repeated 5-column groups: No | a | b | c | d.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import pdfplumber

LOGGER = logging.getLogger("exam_solution_extractor")
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
OPTION_LABELS = ("a", "b", "c", "d")


class ExtractionError(RuntimeError):
    """Raised when a file cannot be converted or parsed."""


@dataclass(frozen=True)
class Observation:
    question: int
    marks: tuple[str, ...]
    page: int


@dataclass
class AnswerRecord:
    question: int
    answer: str | None
    marks: list[str]
    status: str
    pages: list[int]


TABLE_SETTING_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance": 4,
        "join_tolerance": 4,
        "intersection_tolerance": 6,
        "edge_min_length": 8,
        "text_x_tolerance": 2,
        "text_y_tolerance": 2,
    },
    {
        "vertical_strategy": "lines_strict",
        "horizontal_strategy": "lines_strict",
        "snap_tolerance": 5,
        "join_tolerance": 5,
        "intersection_tolerance": 7,
        "edge_min_length": 8,
        "text_x_tolerance": 2,
        "text_y_tolerance": 2,
    },
    {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "min_words_vertical": 1,
        "min_words_horizontal": 1,
        "intersection_tolerance": 6,
        "text_x_tolerance": 3,
        "text_y_tolerance": 3,
    },
)


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def parse_question_number(cell: str) -> int | None:
    match = re.fullmatch(r"\s*(\d{1,4})\s*", cell)
    return int(match.group(1)) if match else None


def is_marked(cell: str) -> bool:
    """Return True when an answer-option cell contains a mark.

    In the supplied files the mark is "x". The short-token fallback also
    accepts common check marks produced by other editors.
    """
    value = normalize_cell(cell).lower()
    if not value:
        return False
    compact = re.sub(r"\s+", "", value)
    known = {"x", "×", "✓", "✔", "☑", "●", "•", "■", "1"}
    if compact in known:
        return True
    # Option cells should not contain prose. A short non-empty symbol/token is
    # safer to treat as a mark and surface in validation than silently ignore.
    return len(compact) <= 3 and compact not in OPTION_LABELS


def parse_table_rows(
    tables: Sequence[Sequence[Sequence[Any] | None]],
    page_number: int,
) -> tuple[list[Observation], list[list[list[str]]]]:
    observations: list[Observation] = []
    normalized_tables: list[list[list[str]]] = []

    for table in tables:
        normalized_table: list[list[str]] = []
        for raw_row in table:
            if raw_row is None:
                continue
            row = [normalize_cell(cell) for cell in raw_row]
            normalized_table.append(row)

            # A row may contain one group (5 columns) or two groups (10 cols).
            # Scan for a numeric question cell followed by four option cells.
            for index, cell in enumerate(row):
                question = parse_question_number(cell)
                if question is None or index + len(OPTION_LABELS) >= len(row):
                    continue

                option_cells = row[index + 1 : index + 1 + len(OPTION_LABELS)]
                marks = tuple(
                    label
                    for label, option_cell in zip(OPTION_LABELS, option_cells)
                    if is_marked(option_cell)
                )
                observations.append(
                    Observation(question=question, marks=marks, page=page_number)
                )
        if normalized_table:
            normalized_tables.append(normalized_table)

    return observations, normalized_tables


def choose_best_page_tables(page: pdfplumber.page.Page, page_number: int) -> tuple[list[Observation], dict[str, Any]]:
    """Select the most reliable table extraction for one page.

    Vector-line strategies are preferred whenever they find question rows. The
    text strategy is only a fallback; on complex Word-generated PDFs it may
    mistakenly combine page metadata and the answer grid into one loose table.
    """
    best_observations: list[Observation] = []
    best_debug: dict[str, Any] = {"page": page_number, "candidate": None, "tables": []}
    best_score: tuple[int, int, int] = (-1, -1, -1)

    def evaluate(candidate_indexes: Sequence[int]) -> None:
        nonlocal best_observations, best_debug, best_score
        for candidate_index in candidate_indexes:
            settings = TABLE_SETTING_CANDIDATES[candidate_index]
            try:
                tables = page.extract_tables(settings) or []
            except Exception as exc:  # pdfplumber can reject malformed vector data
                LOGGER.debug(
                    "Page %s table candidate %s failed: %s",
                    page_number,
                    candidate_index,
                    exc,
                )
                continue

            observations, normalized_tables = parse_table_rows(tables, page_number)
            unique_questions = {obs.question for obs in observations}
            marked_questions = {obs.question for obs in observations if obs.marks}
            score = (
                len(unique_questions),
                len(marked_questions),
                -max(0, len(observations) - len(unique_questions)),
            )
            if score > best_score:
                best_score = score
                best_observations = observations
                best_debug = {
                    "page": page_number,
                    "candidate": candidate_index,
                    "settings": settings,
                    "score": list(score),
                    "tables": normalized_tables,
                }

    # Prefer ruled/vector tables. Only try text-based reconstruction if neither
    # line strategy identifies any question rows.
    evaluate((0, 1))
    if not best_observations:
        evaluate((2,))

    return best_observations, best_debug


def merge_observations(
    observations: Iterable[Observation],
    expected_questions: int | None = None,
) -> list[AnswerRecord]:
    grouped: dict[int, list[Observation]] = defaultdict(list)
    for observation in observations:
        grouped[observation.question].append(observation)

    if expected_questions is not None:
        upper_bound = expected_questions
    elif grouped:
        upper_bound = max(grouped)
    else:
        upper_bound = 0

    records: list[AnswerRecord] = []
    for question in range(1, upper_bound + 1):
        items = grouped.get(question, [])
        pages = sorted({item.page for item in items})
        mark_sets = [set(item.marks) for item in items]
        all_marks = sorted(set().union(*mark_sets) if mark_sets else set())
        nonempty_mark_sets = {tuple(sorted(mark_set)) for mark_set in mark_sets if mark_set}

        if not items or not all_marks:
            status = "missing"
            answer = None
        elif any(len(mark_set) > 1 for mark_set in mark_sets):
            status = "multiple"
            answer = None
        elif len(nonempty_mark_sets) > 1:
            status = "conflict"
            answer = None
        elif len(all_marks) == 1:
            status = "ok"
            answer = all_marks[0]
        else:
            status = "multiple"
            answer = None

        records.append(
            AnswerRecord(
                question=question,
                answer=answer,
                marks=all_marks,
                status=status,
                pages=pages,
            )
        )

    # Preserve unexpected question numbers beyond --expected-questions so the
    # user can see them rather than silently losing data.
    if expected_questions is not None:
        for question in sorted(q for q in grouped if q > expected_questions):
            items = grouped[question]
            all_marks = sorted({mark for item in items for mark in item.marks})
            records.append(
                AnswerRecord(
                    question=question,
                    answer=all_marks[0] if len(all_marks) == 1 else None,
                    marks=all_marks,
                    status="unexpected" if len(all_marks) <= 1 else "multiple",
                    pages=sorted({item.page for item in items}),
                )
            )

    return records


def first_match(pattern: str, text: str, flags: int = re.IGNORECASE) -> str | None:
    match = re.search(pattern, text, flags)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else None


def extract_metadata(full_text: str) -> dict[str, Any]:
    metadata = {
        "quarter": first_match(r"Quarter\s*:\s*(\d+)", full_text),
        "academic_year": first_match(r"Academic\s+year\s*:\s*([^\n]+)", full_text),
        "course_code": first_match(r"Course\s+code\s*:\s*([A-Z]{2,}\s*\d+[A-Z0-9-]*)", full_text),
        "exam_code": first_match(r"Exam\s+code\s*:\s*([A-Z0-9-]+)", full_text),
        "course_name": first_match(
            r"Course\s+name\s*:\s*(.+?)\s+Duration\s*:",
            full_text,
            re.IGNORECASE | re.DOTALL,
        ),
        "duration": first_match(r"Duration\s*:\s*([^\n]+)", full_text),
        "exam_type": first_match(
            r"Type\s+of\s+Exam\s*:\s*(.+?)\s+Maximum\s+mark\s*:",
            full_text,
            re.IGNORECASE | re.DOTALL,
        ),
        "maximum_mark": first_match(r"Maximum\s+mark\s*:\s*([0-9.]+)", full_text),
    }
    return metadata


def find_libreoffice(explicit_path: str | None = None) -> str:
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    candidates.extend(["libreoffice", "soffice"])

    # Common Windows and macOS locations.
    candidates.extend(
        [
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        ]
    )

    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        path = Path(candidate)
        if path.is_file():
            return str(path)

    raise ExtractionError(
        "DOCX input requires LibreOffice. Install LibreOffice or pass "
        "--libreoffice /path/to/soffice."
    )


def convert_docx_to_pdf(
    docx_path: Path,
    temp_dir: Path,
    libreoffice_path: str | None = None,
) -> Path:
    executable = find_libreoffice(libreoffice_path)
    command = [
        executable,
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(temp_dir),
        str(docx_path),
    ]
    LOGGER.info("Converting DOCX to PDF: %s", docx_path.name)
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
        check=False,
    )
    expected_pdf = temp_dir / f"{docx_path.stem}.pdf"
    if completed.returncode != 0 or not expected_pdf.is_file():
        raise ExtractionError(
            "LibreOffice conversion failed for "
            f"{docx_path}.\nstdout: {completed.stdout}\nstderr: {completed.stderr}"
        )
    return expected_pdf


def extract_from_pdf(
    pdf_path: Path,
    source_path: Path,
    expected_questions: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_observations: list[Observation] = []
    page_debug: list[dict[str, Any]] = []
    page_texts: list[str] = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                page_texts.append(page.extract_text(x_tolerance=2, y_tolerance=2) or "")
                observations, debug = choose_best_page_tables(page, page_number)
                all_observations.extend(observations)
                page_debug.append(debug)
    except Exception as exc:
        raise ExtractionError(f"Could not read PDF {pdf_path}: {exc}") from exc

    records = merge_observations(all_observations, expected_questions)
    full_text = "\n".join(page_texts)
    metadata = extract_metadata(full_text)

    ok_count = sum(record.status == "ok" for record in records)
    missing = [record.question for record in records if record.status == "missing"]
    multiple = [record.question for record in records if record.status == "multiple"]
    conflicts = [record.question for record in records if record.status == "conflict"]
    unexpected = [record.question for record in records if record.status == "unexpected"]

    result = {
        "schema_version": "1.0",
        "source": {
            "file": source_path.name,
            "path": str(source_path.resolve()),
            "type": source_path.suffix.lower().lstrip("."),
        },
        "metadata": metadata,
        "answers": [asdict(record) for record in records],
        "summary": {
            "total_answer_rows": len(records),
            "valid_answers": ok_count,
            "missing_count": len(missing),
            "missing_questions": missing,
            "multiple_count": len(multiple),
            "multiple_questions": multiple,
            "conflict_count": len(conflicts),
            "conflict_questions": conflicts,
            "unexpected_count": len(unexpected),
            "unexpected_questions": unexpected,
            "complete": bool(records) and not (missing or multiple or conflicts),
        },
        "extraction": {
            "engine": "pdfplumber",
            "docx_conversion": source_path.suffix.lower() == ".docx",
            "pages_processed": len(page_debug),
        },
    }
    return result, page_debug


def extract_file(
    source_path: Path,
    expected_questions: int | None = None,
    libreoffice_path: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_path = source_path.expanduser().resolve()
    if not source_path.is_file():
        raise ExtractionError(f"Input file does not exist: {source_path}")
    if source_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(f"Unsupported file type: {source_path.suffix}")

    if source_path.suffix.lower() == ".pdf":
        return extract_from_pdf(source_path, source_path, expected_questions)

    with tempfile.TemporaryDirectory(prefix="exam_solution_") as temp_name:
        temp_dir = Path(temp_name)
        pdf_path = convert_docx_to_pdf(source_path, temp_dir, libreoffice_path)
        return extract_from_pdf(pdf_path, source_path, expected_questions)


def write_json(result: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(result: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source = result["source"]
    metadata = result["metadata"]
    fieldnames = [
        "source_file",
        "source_type",
        "course_code",
        "course_name",
        "exam_code",
        "quarter",
        "academic_year",
        "question",
        "answer",
        "marks",
        "status",
        "pages",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in result["answers"]:
            writer.writerow(
                {
                    "source_file": source["file"],
                    "source_type": source["type"],
                    "course_code": metadata.get("course_code") or "",
                    "course_name": metadata.get("course_name") or "",
                    "exam_code": metadata.get("exam_code") or "",
                    "quarter": metadata.get("quarter") or "",
                    "academic_year": metadata.get("academic_year") or "",
                    "question": record["question"],
                    "answer": record["answer"] or "",
                    "marks": "|".join(record["marks"]),
                    "status": record["status"],
                    "pages": "|".join(str(page) for page in record["pages"]),
                }
            )


def write_debug(debug_data: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(debug_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def result_basename(source_path: Path) -> str:
    # Include the original extension to avoid collisions when matching DOCX/PDF
    # versions with the same stem are processed together.
    return f"{source_path.stem}__{source_path.suffix.lower().lstrip('.')}"


def collect_input_files(input_path: Path, recursive: bool) -> list[Path]:
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ExtractionError(f"Unsupported file type: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise ExtractionError(f"Input path does not exist: {input_path}")

    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    files = sorted(
        path for path in iterator if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ExtractionError(f"No PDF or DOCX files found in {input_path}")
    return files


def write_batch_summary(results: list[dict[str, Any]], output_dir: Path, output_format: str) -> None:
    summary_rows = []
    for result in results:
        summary_rows.append(
            {
                "source_file": result["source"]["file"],
                "source_type": result["source"]["type"],
                "course_code": result["metadata"].get("course_code"),
                "exam_code": result["metadata"].get("exam_code"),
                **result["summary"],
            }
        )

    if output_format in {"json", "both"}:
        write_json(
            {
                "schema_version": "1.0",
                "files_processed": len(results),
                "results": summary_rows,
            },
            output_dir / "batch_summary.json",
        )

    if output_format in {"csv", "both"}:
        output_path = output_dir / "batch_summary.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if summary_rows:
            fieldnames = [
                "source_file",
                "source_type",
                "course_code",
                "exam_code",
                "total_answer_rows",
                "valid_answers",
                "missing_count",
                "multiple_count",
                "conflict_count",
                "unexpected_count",
                "complete",
                "missing_questions",
                "multiple_questions",
                "conflict_questions",
                "unexpected_questions",
            ]
            with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in summary_rows:
                    serialized = dict(row)
                    for key in (
                        "missing_questions",
                        "multiple_questions",
                        "conflict_questions",
                        "unexpected_questions",
                    ):
                        serialized[key] = "|".join(str(value) for value in serialized.get(key, []))
                    writer.writerow({field: serialized.get(field, "") for field in fieldnames})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a-d multiple-choice answers from PDF/DOCX solution files. "
            "DOCX processing requires LibreOffice."
        )
    )
    parser.add_argument("input", type=Path, help="A PDF/DOCX file or a directory containing them")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("extracted_answers"),
        help="Directory for JSON/CSV outputs (default: extracted_answers)",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv", "both"),
        default="json",
        help="Output format (default: json)",
    )
    parser.add_argument(
        "--expected-questions",
        type=int,
        default=None,
        help="Expected question count, e.g. 100. Missing rows are then reported explicitly.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search input directories recursively",
    )
    parser.add_argument(
        "--libreoffice",
        default=None,
        help="Path to LibreOffice/soffice executable for DOCX conversion",
    )
    parser.add_argument(
        "--debug-tables",
        action="store_true",
        help="Write the raw table extraction selected for each page",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 2 when any result is incomplete/ambiguous",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    # Keep verbose mode useful without flooding the terminal with low-level
    # PDF object/token traces from pdfminer.
    logging.getLogger("pdfminer").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    try:
        input_files = collect_input_files(args.input, args.recursive)
    except ExtractionError as exc:
        LOGGER.error("%s", exc)
        return 1

    output_dir: Path = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    failed = 0
    incomplete = 0

    for index, source_path in enumerate(input_files, start=1):
        LOGGER.info("[%s/%s] Processing %s", index, len(input_files), source_path)
        try:
            result, debug_data = extract_file(
                source_path,
                expected_questions=args.expected_questions,
                libreoffice_path=args.libreoffice,
            )
        except ExtractionError as exc:
            failed += 1
            LOGGER.error("Failed: %s", exc)
            continue

        base = result_basename(source_path)
        if args.format in {"json", "both"}:
            write_json(result, output_dir / f"{base}_answers.json")
        if args.format in {"csv", "both"}:
            write_csv(result, output_dir / f"{base}_answers.csv")
        if args.debug_tables:
            write_debug(debug_data, output_dir / f"{base}_debug_tables.json")

        results.append(result)
        summary = result["summary"]
        if not summary["complete"]:
            incomplete += 1
        LOGGER.info(
            "Extracted %s/%s valid answers; missing=%s, multiple=%s, conflicts=%s",
            summary["valid_answers"],
            summary["total_answer_rows"],
            summary["missing_count"],
            summary["multiple_count"],
            summary["conflict_count"],
        )

    if results:
        write_batch_summary(results, output_dir, args.format)

    LOGGER.info(
        "Done. Successful=%s, failed=%s, incomplete=%s, output=%s",
        len(results),
        failed,
        incomplete,
        output_dir,
    )

    if failed:
        return 1
    if args.strict and incomplete:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
