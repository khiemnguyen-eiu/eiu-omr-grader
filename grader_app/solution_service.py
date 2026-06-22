from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from .models import QUESTION_COUNT, SolutionKey, normalize_option

ROOT = Path(__file__).resolve().parents[1]
SOLUTION_EXTRACTOR_ROOT = ROOT / "solution" / "exam_solution_extractor"


def _ensure_solution_imports() -> None:
    path = str(SOLUTION_EXTRACTOR_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


def extract_solution_file(source_path: Path, libreoffice_path: str | None = None) -> SolutionKey:
    _ensure_solution_imports()
    from extract_answers import extract_file

    result, _debug = extract_file(source_path, expected_questions=QUESTION_COUNT, libreoffice_path=libreoffice_path)
    return solution_key_from_result(result, source=str(source_path))


def load_solution_json(path: Path) -> SolutionKey:
    data = json.loads(path.read_text(encoding="utf-8"))
    return solution_key_from_result(data, source=str(path))


def solution_key_from_result(result: dict[str, Any], source: str = "") -> SolutionKey:
    metadata = dict(result.get("metadata") or {})
    exam_code = str(metadata.get("exam_code") or "")
    answers: dict[int, str | None] = {}
    for item in result.get("answers") or []:
        question = int(item.get("question"))
        answers[question] = normalize_option(item.get("answer"))
    for question in range(1, QUESTION_COUNT + 1):
        answers.setdefault(question, None)
    return SolutionKey(exam_code=exam_code, answers=answers, source=source or "extracted", metadata=metadata)


def parse_manual_answers(exam_code: str, text: str) -> SolutionKey:
    tokens = re.findall(r"[A-Ea-e]", text or "")
    answers = {
        question: normalize_option(tokens[question - 1]) if question <= len(tokens) else None
        for question in range(1, QUESTION_COUNT + 1)
    }
    return SolutionKey(exam_code=str(exam_code).strip(), answers=answers, source="manual", metadata={"exam_code": exam_code})


def key_to_rows(key: SolutionKey) -> list[dict[str, Any]]:
    return [{"question": question, "answer": key.answers.get(question) or ""} for question in range(1, QUESTION_COUNT + 1)]


def key_from_rows(exam_code: str, rows: list[dict[str, Any]], source: str = "edited") -> SolutionKey:
    answers: dict[int, str | None] = {}
    for row in rows:
        question = int(row.get("question") or 0)
        if 1 <= question <= QUESTION_COUNT:
            answers[question] = normalize_option(row.get("answer"))
    for question in range(1, QUESTION_COUNT + 1):
        answers.setdefault(question, None)
    return SolutionKey(exam_code=str(exam_code).strip(), answers=answers, source=source, metadata={"exam_code": exam_code})


def save_solution_key(key: SolutionKey, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"solution_{key.exam_code or 'unknown'}.json"
    payload = {
        "schema_version": "grader_app_solution_1.0",
        "source": key.source,
        "metadata": {**key.metadata, "exam_code": key.exam_code},
        "answers": [
            {
                "question": question,
                "answer": (key.answers.get(question) or "").lower() or None,
                "status": "ok" if key.answers.get(question) else "missing",
            }
            for question in range(1, QUESTION_COUNT + 1)
        ],
        "summary": {
            "total_answer_rows": QUESTION_COUNT,
            "valid_answers": key.valid_count,
            "complete": key.is_complete,
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

