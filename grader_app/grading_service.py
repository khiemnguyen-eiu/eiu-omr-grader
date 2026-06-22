from __future__ import annotations

from .models import GradeResult, QuestionGrade, SolutionKey, StudentSheet, normalize_exam_code


def grade_students(students: list[StudentSheet], keys: dict[str, SolutionKey]) -> list[GradeResult]:
    normalized_keys = {normalize_exam_code(code): key for code, key in keys.items()}
    return [grade_student(student, normalized_keys) for student in students]


def grade_student(student: StudentSheet, keys: dict[str, SolutionKey]) -> GradeResult:
    exam_code = normalize_exam_code(student.exam_code)
    key = keys.get(exam_code)
    flags: list[str] = []
    if not student.candidate_number or "?" in student.candidate_number:
        flags.append("candidate needs review")
    if not student.exam_code or "?" in student.exam_code:
        flags.append("exam code needs review")
    if student.status != "accepted":
        flags.append(f"omr status: {student.status}")
    if key is None:
        details = [
            QuestionGrade(q, student.answers.get(q), None, student.answer_statuses.get(q, ""), "missing_key")
            for q in range(1, 101)
        ]
        return GradeResult(
            document_id=student.document_id,
            candidate_number=student.candidate_number,
            exam_code=student.exam_code,
            score=0,
            total=100,
            percentage=0.0,
            status="missing_key",
            flags=[*flags, f"no solution for exam code {student.exam_code}"],
            details=details,
        )
    if not key.is_complete:
        flags.append("solution key incomplete")

    score = 0
    details: list[QuestionGrade] = []
    for question in range(1, 101):
        student_answer = student.answers.get(question)
        correct_answer = key.answers.get(question)
        omr_status = student.answer_statuses.get(question, "")
        if not correct_answer:
            result = "missing_key"
        elif not student_answer:
            result = "blank"
        elif omr_status not in {"", "single"}:
            result = omr_status
        elif student_answer == correct_answer:
            result = "correct"
            score += 1
        else:
            result = "incorrect"
        details.append(QuestionGrade(question, student_answer, correct_answer, omr_status, result))

    return GradeResult(
        document_id=student.document_id,
        candidate_number=student.candidate_number,
        exam_code=student.exam_code,
        score=score,
        total=100,
        percentage=round(score / 100 * 100, 2),
        status="graded",
        flags=flags,
        details=details,
    )


def summary_rows(results: list[GradeResult]) -> list[dict[str, object]]:
    return [
        {
            "document_id": result.document_id,
            "candidate_number": result.candidate_number,
            "exam_code": result.exam_code,
            "score": result.score,
            "total": result.total,
            "percentage": result.percentage,
            "status": result.status,
            "flags": "; ".join(result.flags),
        }
        for result in results
    ]


def detail_rows(results: list[GradeResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        for detail in result.details:
            rows.append(
                {
                    "document_id": result.document_id,
                    "candidate_number": result.candidate_number,
                    "exam_code": result.exam_code,
                    "question": detail.question,
                    "student_answer": detail.student_answer or "",
                    "correct_answer": detail.correct_answer or "",
                    "omr_status": detail.status,
                    "result": detail.result,
                }
            )
    return rows

