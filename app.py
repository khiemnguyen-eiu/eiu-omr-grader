from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from grader_app.correction_service import apply_corrections
from grader_app.email_service import build_email_drafts, send_email_draft
from grader_app.export_service import export_reports
from grader_app.gradebook_service import combined_grade_rows, enriched_summary_rows, load_gradebook
from grader_app.grading_service import detail_rows, grade_students, summary_rows
from grader_app.models import QUESTION_COUNT, SolutionKey
from grader_app.omr_service import detected_exam_codes, load_students, load_summary, run_omr
from grader_app.pdf_images import convert_pdf_to_images, copy_input_file, create_run_dir, save_uploaded_file
from grader_app.roster_service import extract_roster_file, load_roster, matched_roster_count
from grader_app.solution_service import (
    extract_solution_file,
    key_from_rows,
    key_to_rows,
    load_solution_json,
    save_solution_key,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_SCAN = ROOT / "SQTMD 458_C26061912520.pdf"
DEFAULT_OUTPUT = ROOT / "output"
DEFAULT_SOLUTION_DIR = ROOT / "solution" / "output"
DEFAULT_ROSTER_JSON = ROOT / "students_listing" / "exam_roster_cv_bundle" / "sample_output" / "result.json"
DEFAULT_ROSTER_SCAN = ROOT / "students_listing" / "exam_roster_cv_bundle" / "SQTMD 458_C26061912570_rotated.pdf"
DEFAULT_GRADEBOOK = ROOT / "CSW 303 (202631) Grades.xlsx"


def main() -> None:
    st.set_page_config(page_title="EIU OMR Grader", layout="wide")
    _init_state()
    st.title("EIU OMR Grader")
    st.caption("Extract, review, correct, and grade 100-question EIU OMR answer sheets.")

    tabs = st.tabs(["Scan Extraction", "OMR Review", "Solutions", "Roster & Gradebook", "Autograding", "Exports", "Emails"])
    with tabs[0]:
        scan_extraction_tab()
    with tabs[1]:
        omr_review_tab()
    with tabs[2]:
        solutions_tab()
    with tabs[3]:
        roster_gradebook_tab()
    with tabs[4]:
        autograding_tab()
    with tabs[5]:
        exports_tab()
    with tabs[6]:
        emails_tab()


def _init_state() -> None:
    st.session_state.setdefault("run_dir", None)
    st.session_state.setdefault("output_dir", DEFAULT_OUTPUT if DEFAULT_OUTPUT.exists() else None)
    st.session_state.setdefault("students", load_students(DEFAULT_OUTPUT) if DEFAULT_OUTPUT.exists() else [])
    st.session_state.setdefault("solutions", {})
    st.session_state.setdefault("grades", [])
    st.session_state.setdefault("roster", [])
    st.session_state.setdefault("gradebook", None)
    st.session_state.setdefault("email_drafts", [])
    st.session_state.setdefault("email_send_results", [])
    st.session_state.setdefault("review_index", 0)
    st.session_state.setdefault("progress_events", [])


def scan_extraction_tab() -> None:
    st.subheader("1. Select and Extract a Scan")
    left, right = st.columns([2, 1])
    with left:
        uploaded = st.file_uploader("Upload scanned PDF", type=["pdf"])
        scan_path_text = st.text_input("Or use a PDF path on this machine", str(DEFAULT_SCAN) if DEFAULT_SCAN.exists() else "")
        existing_output_text = st.text_input(
            "Or load previous OMR output folder",
            str(st.session_state.output_dir or DEFAULT_OUTPUT),
            help="Use a folder that contains `json/*.json`, such as `output` or `grader_runs/<timestamp>/output`.",
        )
    with right:
        st.metric("Loaded sheets", len(st.session_state.students))
        if st.session_state.output_dir:
            st.write(f"Output: `{st.session_state.output_dir}`")

    if st.button("Load Previous OMR Output"):
        try:
            output_dir = _resolve_omr_output_dir(Path(existing_output_text))
            _reload_students(output_dir)
            st.success(f"Loaded {len(st.session_state.students)} sheets from `{output_dir}`.")
        except Exception as exc:
            st.error(f"Loading previous output failed: {exc}")

    if st.button("Extract Answers From PDF", type="primary"):
        try:
            run_dir = create_run_dir(ROOT / "grader_runs")
            st.session_state.run_dir = run_dir
            if uploaded is not None:
                scan_path = save_uploaded_file(uploaded, run_dir / "input")
            else:
                scan_path = copy_input_file(Path(scan_path_text), run_dir / "input")

            with st.spinner("Converting PDF pages to images..."):
                convert_pdf_to_images(scan_path, run_dir / "images")

            progress_area = st.empty()

            def progress(event: str, payload: dict[str, object]) -> None:
                st.session_state.progress_events.append({"event": event, **payload})
                if event == "image_done":
                    result = payload.get("result") or {}
                    progress_area.info(
                        f"Processed {result.get('document_id', '')}: {result.get('overall_status', '')}"
                    )

            with st.spinner("Running OMR extraction..."):
                run_omr(run_dir / "images", run_dir / "output", progress_callback=progress)
            _reload_students(run_dir / "output")
            st.success(f"Extraction complete: {len(st.session_state.students)} sheets loaded.")
        except Exception as exc:
            st.error(f"Extraction failed: {exc}")

    summary = load_summary(Path(st.session_state.output_dir)) if st.session_state.output_dir else None
    if summary:
        st.subheader("Extraction Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", summary.get("total_images", 0))
        c2.metric("Accepted", summary.get("accepted", 0))
        c3.metric("Needs review", summary.get("needs_review", 0))
        c4.metric("Rejected", summary.get("rejected", 0))
        st.dataframe(pd.DataFrame(summary.get("results", [])), use_container_width=True)


def omr_review_tab() -> None:
    st.subheader("2. Review and Correct OMR")
    students = st.session_state.students
    if not students:
        st.info("Load or extract OMR results first.")
        return

    st.session_state.review_index = max(0, min(st.session_state.review_index, len(students) - 1))
    nav_a, nav_b, nav_c, nav_d = st.columns([1, 1, 1.4, 4])
    if nav_a.button("Previous", disabled=st.session_state.review_index == 0):
        st.session_state.review_index -= 1
        st.rerun()
    if nav_b.button("Next", disabled=st.session_state.review_index >= len(students) - 1):
        st.session_state.review_index += 1
        st.rerun()
    next_review = _next_needs_review_index(students, st.session_state.review_index)
    if nav_c.button("Next Needs Review", disabled=next_review is None):
        st.session_state.review_index = next_review or 0
        st.rerun()
    student = students[st.session_state.review_index]
    nav_d.write(f"Sheet {st.session_state.review_index + 1} of {len(students)}: `{student.document_id}`")

    image_col, edit_col = st.columns([0.65, 1.35])
    with image_col:
        if student.overlay_path and student.overlay_path.exists():
            st.image(student.overlay_path.read_bytes(), caption="OMR overlay", use_container_width=True)
        elif student.aligned_path and student.aligned_path.exists():
            st.image(student.aligned_path.read_bytes(), caption="Aligned sheet", use_container_width=True)
        else:
            st.warning("No overlay or aligned image found for this sheet.")

    with edit_col:
        st.write(f"Status: `{student.status}`")
        candidate = st.text_input("Candidate number", student.candidate_number, key=f"candidate_{student.document_id}")
        exam_code = st.text_input("Exam code", student.exam_code, key=f"exam_{student.document_id}")
        filter_mode = st.selectbox("Answer grid filter", ["All", "Blanks/review only"], key="review_filter")
        edited_frames = []
        ranges = ((1, 25), (26, 50), (51, 75), (76, 100))
        for column, (start, end) in zip(st.columns(4), ranges):
            with column:
                st.caption(f"Q{start}-Q{end}")
                rows = []
                for question in range(start, end + 1):
                    status = student.answer_statuses.get(question, "")
                    if filter_mode == "Blanks/review only" and status == "single":
                        continue
                    rows.append(
                        {
                            "question": question,
                            "answer": student.answers.get(question) or "",
                            "review": "BLANK" if not student.answers.get(question) else "",
                        }
                    )
                review_df = pd.DataFrame(rows)
                edited_frames.append(
                    st.data_editor(
                        review_df.style.apply(_highlight_blank_review_rows, axis=1),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "question": st.column_config.NumberColumn("Q", disabled=True, width="small"),
                            "answer": st.column_config.SelectboxColumn("Ans", options=["", "A", "B", "C", "D", "E"], width="small"),
                            "review": st.column_config.TextColumn("Review", disabled=True, width="small"),
                        },
                        key=f"answers_{student.document_id}_{filter_mode}_{start}_{end}",
                    )
                )
        if st.button("Apply Correction", type="primary"):
            document_id = student.document_id
            answers = dict(student.answers)
            for edited in edited_frames:
                for row in edited.to_dict("records"):
                    answers[int(row["question"])] = row.get("answer") or None
            apply_corrections(student.json_path, candidate, exam_code, answers)
            _reload_students(Path(st.session_state.output_dir))
            for index, item in enumerate(st.session_state.students):
                if item.document_id == document_id:
                    st.session_state.review_index = index
                    break
            st.success("Correction applied and overlay rebuilt.")
            st.rerun()


def solutions_tab() -> None:
    st.subheader("3. Load and Edit Solution Keys")
    students = st.session_state.students
    codes = detected_exam_codes(students)
    if codes:
        st.write("Detected exam codes: " + ", ".join(f"`{code}`" for code in codes))
    else:
        st.info("No clean exam codes detected yet. You can still add keys manually.")

    with st.expander("Load existing solution JSON files", expanded=True):
        default_jsons = sorted(DEFAULT_SOLUTION_DIR.glob("*_answers.json")) if DEFAULT_SOLUTION_DIR.exists() else []
        selected_json = st.selectbox("Existing solution JSON", [""] + [str(path) for path in default_jsons])
        if st.button("Load Selected JSON") and selected_json:
            key = load_solution_json(Path(selected_json))
            st.session_state.solutions[key.exam_code] = key
            st.success(f"Loaded key for exam code {key.exam_code}.")

    with st.expander("Extract from DOCX/PDF"):
        solution_upload = st.file_uploader("Upload solution DOCX/PDF", type=["docx", "pdf"], key="solution_upload")
        solution_path_text = st.text_input("Or use solution file path")
        libreoffice_path = st.text_input("LibreOffice path for DOCX (optional)")
        if st.button("Extract Solution"):
            try:
                run_dir = Path(st.session_state.run_dir or create_run_dir(ROOT / "grader_runs"))
                st.session_state.run_dir = run_dir
                source = (
                    save_uploaded_file(solution_upload, run_dir / "solutions")
                    if solution_upload is not None
                    else Path(solution_path_text)
                )
                key = extract_solution_file(source, libreoffice_path or None)
                st.session_state.solutions[key.exam_code] = key
                save_solution_key(key, run_dir / "solutions")
                st.success(f"Extracted {key.valid_count}/100 answers for exam code {key.exam_code}.")
            except Exception as exc:
                st.error(f"Solution extraction failed: {exc}")

    with st.expander("Manual 100-answer entry"):
        manual_code = st.text_input("Manual exam code")
        manual_rows = []
        ranges = ((1, 25), (26, 50), (51, 75), (76, 100))
        for column, (start, end) in zip(st.columns(4), ranges):
            with column:
                st.caption(f"Q{start}-Q{end}")
                for question in range(start, end + 1):
                    manual_rows.append(
                        {
                            "question": question,
                            "answer": st.selectbox(
                                f"Q{question}",
                                ["", "A", "B", "C", "D", "E"],
                                key=f"manual_solution_{question}",
                            ),
                        }
                    )
        if st.button("Create Manual Key"):
            key = key_from_rows(manual_code, manual_rows, source="manual")
            st.session_state.solutions[key.exam_code] = key
            st.success(f"Created manual key with {key.valid_count}/100 answers.")

    if st.session_state.solutions:
        st.subheader("Editable Keys")
    for code, key in list(st.session_state.solutions.items()):
        with st.expander(f"Exam code {code} - {key.valid_count}/100 answers", expanded=not key.is_complete):
            new_code = st.text_input("Exam code", key.exam_code, key=f"key_code_{code}")
            edited = st.data_editor(
                pd.DataFrame(key_to_rows(key)),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "question": st.column_config.NumberColumn("Question", disabled=True),
                    "answer": st.column_config.SelectboxColumn("Answer", options=["", "A", "B", "C", "D", "E"]),
                },
                key=f"solution_editor_{code}",
            )
            if st.button("Apply Key Edits", key=f"apply_key_{code}"):
                updated = key_from_rows(new_code, edited.to_dict("records"), source=key.source)
                st.session_state.solutions.pop(code, None)
                st.session_state.solutions[updated.exam_code] = updated
                if st.session_state.run_dir:
                    save_solution_key(updated, Path(st.session_state.run_dir) / "solutions")
                st.success(f"Saved key for exam code {updated.exam_code}.")
                st.rerun()


def roster_gradebook_tab() -> None:
    st.subheader("4. Import Roster and Gradebook")

    with st.expander("Import roster / candidate list", expanded=True):
        st.caption("Use `result.json` or `candidates.csv` from the roster extractor, or provide the scanned roster PDF/image.")
        roster_upload = st.file_uploader(
            "Upload roster JSON, CSV, PDF, or image",
            type=["json", "csv", "pdf", "png", "jpg", "jpeg", "tif", "tiff"],
            key="roster_upload",
        )
        default_roster = DEFAULT_ROSTER_JSON if DEFAULT_ROSTER_JSON.exists() else DEFAULT_ROSTER_SCAN
        roster_path_text = st.text_input("Or use roster file path", str(default_roster) if default_roster.exists() else "")
        col_a, col_b, col_c = st.columns(3)
        roster_dpi = col_a.number_input("Roster PDF DPI", min_value=120, max_value=400, value=220, step=10)
        roster_language = col_b.text_input("OCR language", "vie")
        save_cell_crops = col_c.checkbox("Save roster cell crops")
        tesseract_path = st.text_input(
            "Tesseract executable path (optional)",
            "",
            help=r"Example: C:\Program Files\Tesseract-OCR\tesseract.exe. Leave blank if Tesseract is on PATH.",
        )
        if st.button("Load Roster", type="primary"):
            try:
                run_dir = Path(st.session_state.run_dir or create_run_dir(ROOT / "grader_runs"))
                st.session_state.run_dir = run_dir
                source = (
                    save_uploaded_file(roster_upload, run_dir / "roster_input")
                    if roster_upload is not None
                    else Path(roster_path_text)
                )
                if source.suffix.lower() in {".json", ".csv"}:
                    roster = load_roster(source)
                else:
                    roster = extract_roster_file(
                        source,
                        run_dir / "roster",
                        dpi=int(roster_dpi),
                        ocr_language=roster_language,
                        save_cell_crops=save_cell_crops,
                        tesseract_cmd=tesseract_path or None,
                    )
                st.session_state.roster = roster
                st.success(f"Loaded {len(roster)} roster candidates.")
            except Exception as exc:
                st.error(f"Roster import failed: {exc}")

        if st.session_state.roster:
            matched = matched_roster_count(
                [student.candidate_number for student in st.session_state.students],
                st.session_state.roster,
            )
            st.write(f"Roster loaded: **{len(st.session_state.roster)}** candidates. OMR matches: **{matched}**.")
            st.dataframe(pd.DataFrame(_roster_rows(st.session_state.roster)), use_container_width=True)

    with st.expander("Import gradebook", expanded=True):
        gradebook_upload = st.file_uploader("Upload gradebook Excel/CSV", type=["xlsx", "xlsm", "xls", "csv"], key="gradebook_upload")
        gradebook_path_text = st.text_input(
            "Or use gradebook file path",
            str(DEFAULT_GRADEBOOK) if DEFAULT_GRADEBOOK.exists() else "",
        )
        sheet_text = st.text_input("Excel sheet name or index", "0")
        if st.button("Load Gradebook", type="primary"):
            try:
                run_dir = Path(st.session_state.run_dir or create_run_dir(ROOT / "grader_runs"))
                st.session_state.run_dir = run_dir
                source = (
                    save_uploaded_file(gradebook_upload, run_dir / "gradebook_input")
                    if gradebook_upload is not None
                    else Path(gradebook_path_text)
                )
                gradebook = load_gradebook(source, sheet_name=_sheet_value(sheet_text))
                st.session_state.gradebook = gradebook
                id_column = gradebook.student_id_column or "not detected"
                st.success(f"Loaded {gradebook.student_count} gradebook rows. Student ID column: {id_column}.")
            except Exception as exc:
                st.error(f"Gradebook import failed: {exc}")

        if st.session_state.gradebook:
            gradebook = st.session_state.gradebook
            st.write(f"Gradebook loaded: **{gradebook.student_count}** rows. Student ID column: `{gradebook.student_id_column or ''}`")
            st.dataframe(pd.DataFrame(gradebook.rows), use_container_width=True)

    if st.session_state.grades and (st.session_state.roster or st.session_state.gradebook):
        st.subheader("Combined Preview")
        rows = combined_grade_rows(st.session_state.grades, st.session_state.roster, st.session_state.gradebook)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


def autograding_tab() -> None:
    st.subheader("5. Autograde")
    if not st.session_state.students:
        st.info("Load OMR sheets first.")
        return
    if not st.session_state.solutions:
        st.info("Load at least one solution key first.")
        return
    incomplete = [code for code, key in st.session_state.solutions.items() if not key.is_complete]
    if incomplete:
        st.warning("Incomplete solution keys: " + ", ".join(incomplete))

    if st.button("Start Autograding", type="primary"):
        st.session_state.grades = grade_students(st.session_state.students, st.session_state.solutions)
        st.success(f"Graded {len(st.session_state.grades)} sheets.")

    if st.session_state.grades:
        if st.session_state.roster or st.session_state.gradebook:
            rows = combined_grade_rows(st.session_state.grades, st.session_state.roster, st.session_state.gradebook)
        else:
            rows = summary_rows(st.session_state.grades)
        st.dataframe(_sorted_grade_frame(rows), use_container_width=True)
        selected = st.selectbox(
            "View student details",
            [f"{item.candidate_number} | {item.exam_code} | {item.document_id}" for item in st.session_state.grades],
        )
        index = [f"{item.candidate_number} | {item.exam_code} | {item.document_id}" for item in st.session_state.grades].index(selected)
        result = st.session_state.grades[index]
        st.write(f"Score: **{result.score}/{result.total}** ({result.percentage}%)")
        if result.flags:
            st.warning("; ".join(result.flags))
        st.dataframe(pd.DataFrame(detail_rows([result])), use_container_width=True)


def exports_tab() -> None:
    st.subheader("6. Export Reports")
    if not st.session_state.grades:
        st.info("Run autograding first.")
        return
    report_dir_text = st.text_input(
        "Report output folder",
        str((Path(st.session_state.run_dir) / "reports") if st.session_state.run_dir else ROOT / "grader_runs" / "latest_reports"),
    )
    if st.button("Export CSV and JSON Reports", type="primary"):
        paths = export_reports(
            st.session_state.grades,
            Path(report_dir_text),
            roster=st.session_state.roster,
            gradebook=st.session_state.gradebook,
        )
        for label, path in paths.items():
            st.write(f"{label}: `{path}`")
        st.success("Reports exported.")

    st.download_button(
        "Download Grade Summary CSV",
        pd.DataFrame(summary_rows(st.session_state.grades)).to_csv(index=False).encode("utf-8-sig"),
        file_name="grade_summary.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download Grade Details CSV",
        pd.DataFrame(detail_rows(st.session_state.grades)).to_csv(index=False).encode("utf-8-sig"),
        file_name="grade_details.csv",
        mime="text/csv",
    )
    if st.session_state.roster:
        st.download_button(
            "Download Grade Summary With Roster CSV",
            pd.DataFrame(enriched_summary_rows(st.session_state.grades, st.session_state.roster))
            .to_csv(index=False)
            .encode("utf-8-sig"),
            file_name="grade_summary_with_roster.csv",
            mime="text/csv",
        )
    if st.session_state.roster or st.session_state.gradebook:
        st.download_button(
            "Download Combined Gradebook CSV",
            pd.DataFrame(combined_grade_rows(st.session_state.grades, st.session_state.roster, st.session_state.gradebook))
            .to_csv(index=False)
            .encode("utf-8-sig"),
            file_name="gradebook_combined.csv",
            mime="text/csv",
        )


def emails_tab() -> None:
    st.subheader("7. Email Results")
    if not st.session_state.grades:
        st.info("Run autograding first.")
        return
    if not st.session_state.roster:
        st.info("Load the roster first so candidate numbers can be mapped to students.")
        return
    if not st.session_state.gradebook:
        st.info("Load the gradebook first so recipient email addresses can be found.")
        return

    course_code = st.text_input("Course code for email subject", "CSW303")
    if st.button("Build / Refresh Email Drafts", type="primary"):
        st.session_state.email_drafts = build_email_drafts(
            st.session_state.grades,
            st.session_state.students,
            st.session_state.roster,
            st.session_state.gradebook,
            course_code=course_code,
        )
        st.session_state.email_send_results = []

    drafts = st.session_state.email_drafts
    if not drafts:
        st.info("Build email drafts to review messages before sending.")
        return

    st.dataframe(pd.DataFrame(_email_draft_rows(drafts)), use_container_width=True)

    labels = [f"{index + 1}. {draft.student_name} <{draft.recipient or 'missing email'}>" for index, draft in enumerate(drafts)]
    selected_label = st.selectbox("Review email draft", labels)
    selected_index = labels.index(selected_label)
    draft = drafts[selected_index]

    st.write(f"To: `{draft.recipient}`")
    st.write(f"Subject: `{draft.subject}`")
    if draft.flags:
        st.warning("; ".join(draft.flags))
    st.text_area("Plain-text preview", draft.text_body, height=360)
    if draft.attachments:
        st.write("Attachments:")
        for path in draft.attachments:
            st.write(f"- `{path}`")

    with st.expander("Gmail / SMTP settings", expanded=True):
        st.caption("For Gmail, use an App Password, not your normal Google password. The app does not save this value.")
        sender_email = st.text_input("Sender email / Gmail address")
        app_password = st.text_input("Google app password or SMTP password", type="password")
        smtp_host = st.text_input("SMTP host", "smtp.gmail.com")
        smtp_port = st.number_input("SMTP SSL port", min_value=1, max_value=65535, value=465)

    col_a, col_b = st.columns(2)
    if col_a.button("Send Selected Email", disabled=bool(draft.flags)):
        _send_drafts([draft], sender_email, app_password, smtp_host, int(smtp_port))

    confirm_all = st.checkbox("I reviewed the drafts and want to send all ready emails")
    ready_drafts = [item for item in drafts if item.ready_to_send]
    if col_b.button("Send All Ready Emails", disabled=not confirm_all or not ready_drafts):
        _send_drafts(ready_drafts, sender_email, app_password, smtp_host, int(smtp_port))

    if st.session_state.email_send_results:
        st.subheader("Send Results")
        st.dataframe(pd.DataFrame(st.session_state.email_send_results), use_container_width=True)


def _send_drafts(drafts: list[object], sender_email: str, app_password: str, smtp_host: str, smtp_port: int) -> None:
    if not sender_email or not app_password:
        st.error("Sender email and password are required before sending.")
        return
    results = []
    for draft in drafts:
        try:
            send_email_draft(draft, sender_email, app_password, smtp_host=smtp_host, smtp_port=smtp_port)
            results.append({"recipient": draft.recipient, "subject": draft.subject, "status": "sent", "error": ""})
        except Exception as exc:
            results.append({"recipient": draft.recipient, "subject": draft.subject, "status": "failed", "error": str(exc)})
    st.session_state.email_send_results = results


def _email_draft_rows(drafts: list[object]) -> list[dict[str, object]]:
    return [
        {
            "candidate_number": draft.candidate_number,
            "student_id": draft.student_id,
            "student_name": draft.student_name,
            "recipient": draft.recipient,
            "ready": draft.ready_to_send,
            "attachments": len(draft.attachments),
            "flags": "; ".join(draft.flags),
        }
        for draft in drafts
    ]


def _roster_rows(roster: list[object]) -> list[dict[str, object]]:
    return [
        {
            "candidate_number": item.candidate_number,
            "student_id": item.student_id,
            "full_name": item.full_name,
            "last_name": item.last_name,
            "first_name": item.first_name,
            "review_required": item.review_required,
            "review_reasons": "; ".join(item.review_reasons),
        }
        for item in roster
    ]


def _sheet_value(value: str) -> str | int:
    text = str(value or "").strip()
    return int(text) if text.isdigit() else text


def _sorted_grade_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    sort_columns = [
        column
        for column in ("candidate_number", "omr_candidate_number", "document_id", "omr_document_id")
        if column in frame.columns
    ]
    return frame.sort_values(sort_columns) if sort_columns else frame


def _resolve_omr_output_dir(path: Path) -> Path:
    if (path / "json").is_dir():
        return path
    if path.name.lower() == "json" and path.is_dir():
        return path.parent
    raise ValueError("Select an OMR output folder containing a `json` subfolder.")


def _reload_students(output_dir: Path) -> None:
    st.session_state.output_dir = output_dir
    st.session_state.students = load_students(output_dir)
    st.session_state.review_index = 0
    st.session_state.grades = []


def _needs_review(student: object) -> bool:
    raw = getattr(student, "raw", {}) or {}
    validation = raw.get("validation") or {}
    summary = raw.get("summary") or {}
    return (
        getattr(student, "status", "") == "needs_review"
        or bool(validation.get("requires_manual_review"))
        or int(summary.get("blank_count") or 0) > 0
        or int(summary.get("multiple_mark_count") or 0) > 0
        or int(summary.get("uncertain_count") or 0) > 0
        or "?" in getattr(student, "candidate_number", "")
        or "?" in getattr(student, "exam_code", "")
    )


def _next_needs_review_index(students: list[object], current_index: int) -> int | None:
    for offset in range(1, len(students) + 1):
        index = (current_index + offset) % len(students)
        if index != current_index and _needs_review(students[index]):
            return index
    return None


def _highlight_blank_review_rows(row: pd.Series) -> list[str]:
    if row.get("review") == "BLANK" or not row.get("answer"):
        return ["background-color: #ffe5e5"] * len(row)
    return [""] * len(row)


if __name__ == "__main__":
    main()

