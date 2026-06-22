# Exam Solution Answer Extractor

Extract multiple-choice answer keys from **PDF** and **DOCX** solution files and export them as **JSON**, **CSV**, or both.

The program is designed for the supplied EIU solution layout, where each answer table contains one or two repeated groups:

```text
No | a | b | c | d
```

The mark may be `x`, `X`, a check mark, or another short symbol in an option cell.

## Why DOCX is converted to PDF

The supplied DOCX files use floating/positioned Word objects rather than a normal `python-docx` table. LibreOffice converts the document to PDF first, after which the same coordinate-aware table parser is used for both file types. This produces consistent results between a `.docx` and its matching `.pdf`.

## Requirements

- Python 3.10 or newer
- LibreOffice for DOCX input
- Python package in `requirements.txt`

Install the Python dependency:

```bash
python -m pip install -r requirements.txt
```

Install LibreOffice:

- Ubuntu/Debian: `sudo apt install libreoffice`
- Windows/macOS: install LibreOffice from its official installer

## Basic usage

### One PDF, JSON output

```bash
python extract_answers.py solution.pdf \
  --format json \
  --output-dir results \
  --expected-questions 100
```

### One DOCX, CSV output

```bash
python extract_answers.py solution.docx \
  --format csv \
  --output-dir results \
  --expected-questions 100
```

### A directory containing both PDF and DOCX files

```bash
python extract_answers.py ./solutions \
  --format both \
  --output-dir ./results \
  --expected-questions 100
```

Add `--recursive` to search subdirectories.

## Windows example

```powershell
py extract_answers.py "C:\ExamSolutions" `
  --format both `
  --output-dir "C:\ExamResults" `
  --expected-questions 100 `
  --libreoffice "C:\Program Files\LibreOffice\program\soffice.exe"
```

The `--libreoffice` argument is normally unnecessary when LibreOffice is in `PATH`.

## Output files

For an input named `Final01_Solution.docx`, the program writes names such as:

```text
Final01_Solution__docx_answers.json
Final01_Solution__docx_answers.csv
```

The source extension is included to prevent a `.docx` and `.pdf` with the same stem from overwriting each other.

For a batch, it also writes:

```text
batch_summary.json
batch_summary.csv
```

## JSON structure

```json
{
  "source": {
    "file": "Final01_Solution.docx",
    "type": "docx"
  },
  "metadata": {
    "course_code": "CSW 303",
    "exam_code": "123"
  },
  "answers": [
    {
      "question": 1,
      "answer": "b",
      "marks": ["b"],
      "status": "ok",
      "pages": [1]
    }
  ],
  "summary": {
    "valid_answers": 100,
    "missing_count": 0,
    "multiple_count": 0,
    "conflict_count": 0,
    "complete": true
  }
}
```

## Validation statuses

- `ok`: exactly one answer was found.
- `missing`: no option was marked.
- `multiple`: more than one option was marked in a row.
- `conflict`: duplicate observations disagree.
- `unexpected`: question number is larger than `--expected-questions`.

Use `--strict` when integrating with another pipeline. It returns exit code `2` if any processed file is incomplete or ambiguous.

## Debugging

Add `--debug-tables` to save the table data selected from each page:

```bash
python extract_answers.py solution.pdf \
  --format json \
  --debug-tables \
  --output-dir results
```

Add `--verbose` for detailed command-line logs.

## Scope

This version supports digitally generated PDFs and DOCX files that preserve ruled answer tables. A scanned/image-only PDF would need an OCR or computer-vision fallback and should be treated as a separate extraction mode because its reliability depends on scan quality, rotation, and resolution.
