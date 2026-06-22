# EIU OMR Grader

A local Streamlit web app for grading EIU 100-question multiple-choice OMR exams. It can extract scanned answer sheets, review and correct OMR results, load solution keys, match rosters/gradebooks, export reports, and prepare result email drafts.

## What Is Included

- `app.py` - Streamlit UI entry point.
- `grader_app/` - grading, correction, roster, gradebook, export, and email services.
- `eiu_omr_release/` - bundled OMR extraction engine and template.
- `solution/exam_solution_extractor/` - bundled PDF/DOCX solution-key extractor.
- `students_listing/exam_roster_cv_bundle/program/` - bundled roster OCR extractor.
- `tests/` - smoke and service tests.

Private exam PDFs, gradebooks, generated output folders, and passwords are intentionally excluded.

## Setup On Windows

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

Optional external tools:

- Install LibreOffice if you want to extract solution keys from DOCX files.
- Install Tesseract OCR with `eng` and `vie` language data if you want to extract candidate rosters from scanned roster PDFs/images.

## Run

```powershell
streamlit run app.py --server.address 0.0.0.0
```

Or run the helper script:

```powershell
.\run_app.ps1
```

Open the local URL printed by Streamlit. To use from a phone/tablet on the same network, open the network URL, usually `http://<computer-ip>:8501`.

## Workflow

1. Upload a scanned answer-sheet PDF and click **Extract Answers From PDF**.
2. Review sheets, correct candidate number, exam code, or answers, then click **Apply Correction**.
3. Load solution keys from JSON, DOCX/PDF, or manual entry.
4. Load roster and gradebook files if needed.
5. Click **Start Autograding**.
6. Export CSV/JSON reports or build email drafts.

The app writes generated files under `grader_runs/<timestamp>/`. Keep these outputs out of Git unless you deliberately create anonymized examples.

## Test

```powershell
py -m pytest
```
