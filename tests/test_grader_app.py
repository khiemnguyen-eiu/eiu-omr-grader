from __future__ import annotations

import csv
from pathlib import Path

from grader_app.email_service import build_email_drafts, infer_email_column
from grader_app.export_service import export_reports
from grader_app.gradebook_service import combined_grade_rows, infer_student_id_column
from grader_app.grading_service import grade_student
from grader_app.models import QUESTION_COUNT, Gradebook, RosterCandidate, SolutionKey, StudentSheet, normalize_option
from grader_app.roster_service import load_roster_csv, matched_roster_count
from grader_app.solution_service import parse_manual_answers
from app import _resolve_omr_output_dir


def make_student(answers: dict[int, str | None], exam_code: str = "123") -> StudentSheet:
    complete_answers = {question: answers.get(question, "A") for question in range(1, QUESTION_COUNT + 1)}
    return StudentSheet(
        document_id="page_001",
        source_file="page_001.png",
        candidate_number="0001",
        exam_code=exam_code,
        status="accepted",
        answers=complete_answers,
        answer_statuses={question: "single" for question in range(1, QUESTION_COUNT + 1)},
        json_path=Path("page_001.json"),
    )


def test_normalize_option_accepts_blank_tokens() -> None:
    assert normalize_option(" a ") == "A"
    assert normalize_option("[BLANK]") is None
    assert normalize_option("z") is None


def test_parse_manual_answers_ignores_separators() -> None:
    key = parse_manual_answers("123", "A, b, C\nD " * 25)
    assert key.exam_code == "123"
    assert key.valid_count == 100
    assert key.answers[1] == "A"
    assert key.answers[2] == "B"


def test_grade_student_scores_correct_and_flags_blank() -> None:
    student = make_student({1: "A", 2: "B", 3: None})
    key = SolutionKey("123", {question: "A" for question in range(1, QUESTION_COUNT + 1)})

    result = grade_student(student, {"123": key})

    assert result.score == 98
    assert result.details[1].result == "incorrect"
    assert result.details[2].result == "blank"


def test_grade_student_reports_missing_key() -> None:
    student = make_student({}, exam_code="321")

    result = grade_student(student, {"123": SolutionKey("123", {})})

    assert result.status == "missing_key"
    assert "no solution for exam code 321" in result.flags


def test_export_reports_writes_summary_and_details(tmp_path: Path) -> None:
    student = make_student({1: "A"})
    key = SolutionKey("123", {question: "A" for question in range(1, QUESTION_COUNT + 1)})
    result = grade_student(student, {"123": key})

    paths = export_reports([result], tmp_path)

    assert paths["summary_csv"].exists()
    assert paths["details_csv"].exists()
    with paths["summary_csv"].open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["candidate_number"] == "0001"
    assert rows[0]["score"] == "100"


def test_roster_candidate_numbers_match_padded_omr_numbers(tmp_path: Path) -> None:
    roster_path = tmp_path / "candidates.csv"
    roster_path.write_text(
        "candidate_number,irn,full_name\n1,2331200005,Student One\n9,2331200121,Student Nine\n",
        encoding="utf-8-sig",
    )

    roster = load_roster_csv(roster_path)

    assert matched_roster_count(["0001", "0009"], roster) == 2


def test_combined_grade_rows_matches_gradebook_by_student_id() -> None:
    student = make_student({1: "A"})
    key = SolutionKey("123", {question: "A" for question in range(1, QUESTION_COUNT + 1)})
    result = grade_student(student, {"123": key})
    roster = [RosterCandidate(candidate_number="1", student_id="2331200005", full_name="Student One")]
    gradebook = Gradebook(
        rows=[{"ID number": "2331200005", "Email address": "student@example.com", "Final Exam (Real)": ""}],
        student_id_column="ID number",
    )

    rows = combined_grade_rows([result], roster, gradebook)

    assert rows[0]["ID number"] == "2331200005"
    assert rows[0]["First name"] == ""
    assert rows[0]["Last name"] == ""
    assert rows[0]["omr_student_id"] == "2331200005"
    assert rows[0]["roster_full_name"] == "Student One"
    assert rows[0]["omr_score"] == 100
    assert rows[0]["gradebook_matched"] is True
    assert "Email address" not in rows[0]
    assert "Final Exam (Real)" not in rows[0]


def test_infer_student_id_column_handles_common_gradebook_headers() -> None:
    rows = [{"Full name": "Student One", "ID number": "2331200005"}]

    assert infer_student_id_column(rows) == "ID number"


def test_email_draft_uses_gradebook_email_and_student_images(tmp_path: Path) -> None:
    original = tmp_path / "page_001.png"
    overlay = tmp_path / "page_001_overlay.png"
    original.write_bytes(b"original")
    overlay.write_bytes(b"overlay")
    student = make_student({1: "B"})
    student.source_file = str(original)
    student.overlay_path = overlay
    key = SolutionKey("123", {question: "A" for question in range(1, QUESTION_COUNT + 1)})
    result = grade_student(student, {"123": key})
    roster = [RosterCandidate(candidate_number="1", student_id="2331200005", full_name="Ignored Name", last_name="Student", first_name="One")]
    gradebook = Gradebook(
        rows=[{"ID number": "2331200005", "Email address": "student@example.com"}],
        student_id_column="ID number",
    )

    drafts = build_email_drafts([result], [student], roster, gradebook)

    assert drafts[0].recipient == "student@example.com"
    assert drafts[0].ready_to_send is True
    assert len(drafts[0].attachments) == 2
    assert drafts[0].student_name == "Student One"
    assert "Dear Student One," in drafts[0].text_body
    assert "Written questions" not in drafts[0].text_body
    assert "Q1: your answer = B, correct answer = A" in drafts[0].text_body


def test_infer_email_column_handles_gradebook_email_header() -> None:
    assert infer_email_column([{"Email address": "student@example.com"}]) == "Email address"


def test_resolve_omr_output_dir_accepts_output_or_json_folder(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    json_dir = output_dir / "json"
    json_dir.mkdir(parents=True)

    assert _resolve_omr_output_dir(output_dir) == output_dir
    assert _resolve_omr_output_dir(json_dir) == output_dir

