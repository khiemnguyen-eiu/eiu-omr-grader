from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QUESTION_COUNT = 100
VALID_OPTIONS = ("A", "B", "C", "D", "E")


def normalize_option(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in {"", "-", "[BLANK]", "BLANK", "NONE", "NAN"}:
        return None
    return text if text in VALID_OPTIONS else None


def normalize_exam_code(value: Any) -> str:
    return str(value or "").strip().replace("?", "")


def normalize_candidate_number(value: Any) -> str:
    digits = "".join(char for char in str(value or "") if char.isdigit())
    return digits.lstrip("0") or ("0" if digits else "")


def normalize_student_id(value: Any) -> str:
    return "".join(char for char in str(value or "").strip() if char.isalnum()).upper()


def display_value(field: dict[str, Any] | None) -> str:
    if not field:
        return ""
    return str(field.get("display_value") or field.get("value") or "")


@dataclass
class StudentSheet:
    document_id: str
    source_file: str
    candidate_number: str
    exam_code: str
    status: str
    answers: dict[int, str | None]
    answer_statuses: dict[int, str]
    json_path: Path
    overlay_path: Path | None = None
    aligned_path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_omr_json(cls, path: Path) -> "StudentSheet":
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        artifacts = data.get("artifacts") or {}
        answers: dict[int, str | None] = {}
        statuses: dict[int, str] = {}
        for question in range(1, QUESTION_COUNT + 1):
            item = (data.get("answers") or {}).get(str(question), {})
            answers[question] = normalize_option(item.get("selected"))
            statuses[question] = str(item.get("status") or "")

        return cls(
            document_id=str(data.get("document_id") or path.stem),
            source_file=str(data.get("source_file") or ""),
            candidate_number=display_value(data.get("candidate_number")),
            exam_code=display_value(data.get("exam_code")),
            status=str(data.get("overall_status") or "unknown"),
            answers=answers,
            answer_statuses=statuses,
            json_path=path,
            overlay_path=_path_or_none(artifacts.get("overlay_image")),
            aligned_path=_path_or_none(artifacts.get("aligned_clean_image") or artifacts.get("aligned_image")),
            raw=data,
        )


@dataclass
class SolutionKey:
    exam_code: str
    answers: dict[int, str | None]
    source: str = "manual"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def valid_count(self) -> int:
        return sum(1 for value in self.answers.values() if value)

    @property
    def is_complete(self) -> bool:
        return self.valid_count == QUESTION_COUNT


@dataclass
class RosterCandidate:
    candidate_number: str
    student_id: str
    full_name: str = ""
    last_name: str = ""
    first_name: str = ""
    review_required: bool = False
    review_reasons: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def candidate_key(self) -> str:
        return normalize_candidate_number(self.candidate_number)

    @property
    def student_key(self) -> str:
        return normalize_student_id(self.student_id)


@dataclass
class Gradebook:
    rows: list[dict[str, Any]]
    source: str = ""
    student_id_column: str | None = None

    @property
    def student_count(self) -> int:
        return len(self.rows)


@dataclass
class QuestionGrade:
    question: int
    student_answer: str | None
    correct_answer: str | None
    status: str
    result: str


@dataclass
class GradeResult:
    document_id: str
    candidate_number: str
    exam_code: str
    score: int
    total: int
    percentage: float
    status: str
    flags: list[str]
    details: list[QuestionGrade]


def _path_or_none(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.exists() else None

