# Exam Candidate-List Computer Vision Extractor

This program processes scanned EIU exam candidate-list forms. It detects the student table, estimates its four corners, aligns the entire page to the table, detects rows and columns, OCRs the exam metadata and candidate information, and saves visual diagnostics for each major stage.

## Extracted fields

Exam-level fields:

- Exam Type
- Quarter
- Academic Year
- Course Name
- Course Code
- Date
- Time
- Duration
- Room

Candidate-level fields:

- Candidate number (`No.` column)
- IRN
- Full name
- Last name (all tokens except the final token)
- First name (the final token)

The table's handwritten `EXAM CODE` is not treated as the candidate number. Handwritten recognition is substantially less reliable than printed OCR, so it is deliberately excluded from the required output.

## System requirements

- Python 3.10 or newer
- Tesseract OCR 5
- Tesseract English and Vietnamese language data (`eng`, `vie`)

Ubuntu/Debian example:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-vie
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows 11:

1. Install Tesseract OCR and include Vietnamese language data.
2. Add the Tesseract installation directory to `PATH`.
3. Create a virtual environment and run `pip install -r requirements.txt`.

When Tesseract is not on `PATH`, add this near the imports in `exam_extract.py`:

```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

## Usage

Process one PDF:

```bash
python exam_extract.py \
  --input "SQTMD 458_C26061912570_rotated.pdf" \
  --output "exam_roster_output" \
  --dpi 220 \
  --ocr-language vie \
  --save-cell-crops \
  --overwrite
```

Process one image:

```bash
python exam_extract.py --input scan.jpg --output output --overwrite
```

Process every supported PDF/image in a directory:

```bash
python exam_extract.py --input scans/ --output output --save-cell-crops --overwrite
```

Use `--verbose` to show OCR output for each detected row in the terminal and in `run.log`.

## Output structure

```text
exam_roster_output/
├── result.json
├── exam_metadata.json
├── candidates.csv
├── processing_summary.json
├── run.log
└── pages/
    └── <source-name>/
        ├── page_001/
        │   ├── 01_input.png
        │   ├── 02_binary.png
        │   ├── 03_grid_mask.png
        │   ├── 04_table_corners.png
        │   ├── 05_aligned.png
        │   ├── 06_aligned_grid_mask.png
        │   ├── 07_horizontal_lines.png
        │   ├── 08_vertical_lines.png
        │   ├── 09_row_column_detection.png
        │   ├── 10_header_roi.png
        │   ├── 10_header_ocr.txt
        │   ├── 11_ocr_overlay.png
        │   ├── 12_contact_sheet.jpg
        │   └── cells/                 # only with --save-cell-crops
        └── page_002/
```

`candidates.csv` repeats the exam metadata on every candidate row, which makes the file convenient for Excel, pandas, database imports, and later exam-processing pipelines.

## Processing stages

1. Render PDF pages at the requested DPI.
2. Convert to an adaptive binary image.
3. Isolate horizontal and vertical table lines using morphology.
4. Find the largest plausible table-grid contour.
5. Estimate its four corners.
6. Apply a perspective transform to the entire page.
7. Detect aligned row and column boundaries.
8. Locate the header area relative to the table's top edge.
9. OCR metadata and the printed candidate cells.
10. Validate output and mark suspicious rows with `review_required=true`.

## Accuracy notes

- Vietnamese printed names are OCRed using the `vie` Tesseract model.
- Every record includes OCR confidence values and review reasons.
- Orange boxes marked `REVIEW` in `11_ocr_overlay.png` identify rows that should be checked manually.
- The first name is interpreted as the final name token. The `last_name` field contains all preceding tokens, including Vietnamese middle names.
- The normalized column template is used only when a grid line is faint or broken. The table itself is still located and aligned from detected image evidence.
