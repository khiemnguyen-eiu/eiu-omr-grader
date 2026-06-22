from __future__ import annotations

import mimetypes
import smtplib
from dataclasses import dataclass, field
from email.message import EmailMessage
from html import escape
from pathlib import Path
from typing import Any

from .models import GradeResult, Gradebook, RosterCandidate, StudentSheet, normalize_candidate_number, normalize_student_id
from .roster_service import roster_map

EMAIL_COLUMN_CANDIDATES = ("email address", "email", "e-mail", "mail")


@dataclass
class EmailDraft:
    document_id: str
    candidate_number: str
    student_id: str
    student_name: str
    recipient: str
    subject: str
    text_body: str
    html_body: str
    attachments: list[Path] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    @property
    def ready_to_send(self) -> bool:
        return bool(self.recipient) and not self.flags


def build_email_drafts(
    results: list[GradeResult],
    students: list[StudentSheet],
    roster: list[RosterCandidate],
    gradebook: Gradebook | None,
    course_code: str = "CSW303",
) -> list[EmailDraft]:
    sheets_by_document = {student.document_id: student for student in students}
    roster_by_candidate = roster_map(roster)
    gradebook_by_student = _gradebook_by_student_id(gradebook)
    email_column = infer_email_column(gradebook.rows) if gradebook else None

    drafts: list[EmailDraft] = []
    for result in results:
        sheet = sheets_by_document.get(result.document_id)
        candidate = roster_by_candidate.get(normalize_candidate_number(result.candidate_number))
        student_id = candidate.student_id if candidate else ""
        gradebook_row = gradebook_by_student.get(normalize_student_id(student_id), {})
        recipient = str(gradebook_row.get(email_column or "") or "").strip()
        student_name = _student_name(candidate, gradebook_row, result.candidate_number)
        attachments = _student_attachments(sheet)
        flags = []
        if not recipient:
            flags.append("missing recipient email")
        if not attachments:
            flags.append("missing student image attachments")
        subject = f"{course_code} Final Exam Result - {student_name}"
        text_body = _text_body(result, student_name, attachments)
        html_body = _html_body(result, student_name, attachments)
        drafts.append(
            EmailDraft(
                document_id=result.document_id,
                candidate_number=result.candidate_number,
                student_id=student_id,
                student_name=student_name,
                recipient=recipient,
                subject=subject,
                text_body=text_body,
                html_body=html_body,
                attachments=attachments,
                flags=flags,
            )
        )
    return drafts


def send_email_draft(
    draft: EmailDraft,
    sender_email: str,
    app_password: str,
    smtp_host: str = "smtp.gmail.com",
    smtp_port: int = 465,
) -> None:
    message = EmailMessage()
    message["From"] = sender_email
    message["To"] = draft.recipient
    message["Subject"] = draft.subject
    message.set_content(draft.text_body)
    message.add_alternative(draft.html_body, subtype="html")

    for attachment in draft.attachments:
        _attach_file(message, attachment)

    with smtplib.SMTP_SSL(smtp_host, smtp_port) as smtp:
        smtp.login(sender_email, app_password)
        smtp.send_message(message)


def infer_email_column(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None
    normalized = {_normalize_header(column): column for column in rows[0]}
    for candidate in EMAIL_COLUMN_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    for column in rows[0]:
        values = [str(row.get(column) or "") for row in rows[:25]]
        if any("@" in value for value in values):
            return column
    return None


def _gradebook_by_student_id(gradebook: Gradebook | None) -> dict[str, dict[str, Any]]:
    if not gradebook or not gradebook.student_id_column:
        return {}
    return {
        normalize_student_id(row.get(gradebook.student_id_column)): row
        for row in gradebook.rows
        if normalize_student_id(row.get(gradebook.student_id_column))
    }


def _student_name(candidate: RosterCandidate | None, gradebook_row: dict[str, Any], fallback: str) -> str:
    if candidate:
        roster_name = " ".join(part for part in (candidate.last_name, candidate.first_name) if part).strip()
        if roster_name:
            return roster_name.title()
    first = str(gradebook_row.get("First name") or "").strip()
    last = str(gradebook_row.get("Last name") or "").strip()
    name = " ".join(part for part in (last, first) if part)
    return name or f"Candidate {fallback}"


def _student_attachments(sheet: StudentSheet | None) -> list[Path]:
    if not sheet:
        return []
    paths = [Path(sheet.source_file) if sheet.source_file else None, sheet.overlay_path]
    return [path for path in paths if path and path.exists()]


def _text_body(result: GradeResult, student_name: str, attachments: list[Path]) -> str:
    deductions = _deduction_lines(result, html=False)
    attachment_sentence = (
        "Your original submitted exam image and processed OMR overlay are attached for reference."
        if len(attachments) >= 2
        else "Your submitted exam image is attached for reference."
    )
    return "\n".join(
        [
            f"Dear {student_name},",
            "",
            f"Here is your result for the CSW303 final exam (exam code {result.exam_code}).",
            "",
            attachment_sentence,
            "",
            "Grade summary",
            "-------------",
            f"- MCQs: {result.score}/{result.total}",
            f"- Total: {result.score}/{result.total} ({result.percentage}%)",
            "",
            "MCQ questions with deducted points",
            "---------------------------------",
            deductions,
            "",
            "If you have any questions about the result, please contact the instructor.",
            "",
            "Best regards,",
            "CSW303 Teaching Team",
        ]
    )


def _html_body(result: GradeResult, student_name: str, attachments: list[Path]) -> str:
    deductions = _deduction_lines(result, html=True)
    attachment_sentence = (
        "Your original submitted exam image and processed OMR overlay are attached for reference."
        if len(attachments) >= 2
        else "Your submitted exam image is attached for reference."
    )
    return f"""
    <html>
      <body>
        <p>Dear {escape(student_name)},</p>
        <p>Here is your result for the CSW303 final exam (exam code {escape(result.exam_code)}).</p>
        <p>{escape(attachment_sentence)}</p>
        <h3>Grade summary</h3>
        <table style="border-collapse:collapse;">
          <tr><th style="border:1px solid #d0d7de;padding:8px;background:#f6f8fa;text-align:left;">Component</th><th style="border:1px solid #d0d7de;padding:8px;background:#f6f8fa;text-align:left;">Score</th></tr>
          <tr><td style="border:1px solid #d0d7de;padding:8px;">MCQs</td><td style="border:1px solid #d0d7de;padding:8px;">{result.score}/{result.total}</td></tr>
          <tr><td style="border:1px solid #d0d7de;padding:8px;">Total</td><td style="border:1px solid #d0d7de;padding:8px;">{result.score}/{result.total} ({result.percentage}%)</td></tr>
        </table>
        <h3>MCQ questions with deducted points</h3>
        {deductions}
        <p>If you have any questions about the result, please contact the instructor.</p>
        <p>Best regards,<br>CSW303 Teaching Team</p>
      </body>
    </html>
    """


def _deduction_lines(result: GradeResult, html: bool) -> str:
    rows = []
    for detail in result.details:
        if detail.result == "correct":
            continue
        if detail.result == "missing_key":
            continue
        student_answer = detail.student_answer or "blank"
        correct_answer = detail.correct_answer or "missing key"
        if html:
            rows.append(
                "<li>"
                f"Q{detail.question}: your answer = {escape(student_answer)}, "
                f"correct answer = {escape(correct_answer)}, deducted = 1"
                "</li>"
            )
        else:
            rows.append(f"- Q{detail.question}: your answer = {student_answer}, correct answer = {correct_answer}, deducted = 1")
    if not rows:
        return "<p>No deducted MCQ points.</p>" if html else "- No deducted MCQ points."
    return f"<ul>{''.join(rows)}</ul>" if html else "\n".join(rows)


def _attach_file(message: EmailMessage, path: Path) -> None:
    mime_type, _encoding = mimetypes.guess_type(path.name)
    maintype, subtype = (mime_type or "application/octet-stream").split("/", 1)
    message.add_attachment(path.read_bytes(), maintype=maintype, subtype=subtype, filename=path.name)


def _normalize_header(value: str) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())
