# Test Report: Attached Two-Page Candidate List

## Command

```bash
python exam_extract.py \
  --input "/mnt/data/SQTMD 458_C26061912570_rotated.pdf" \
  --output "/mnt/data/exam_roster_output" \
  --dpi 220 \
  --ocr-language vie \
  --save-cell-crops \
  --overwrite
```

## Result

- Pages processed: 2
- Candidate rows extracted: 38
- Runtime in this test environment: approximately 31 seconds
- Detected metadata:
  - Exam Type: Final Exam
  - Quarter: 3
  - Academic Year: 2025-2026
  - Course Name: Software Engineering
  - Course Code: CSW 303
  - Date: 18/06/2026
  - Time: 12:45
  - Duration: 90
  - Room: 207.B08

## Visual verification

Each page output contains:

- the original rendered page;
- the adaptive binary image;
- the detected table-line mask;
- the four detected table corners;
- the perspective-aligned page;
- horizontal and vertical line masks;
- row and column overlays;
- the metadata OCR crop and raw OCR text;
- OCR cell-location boxes and a review panel;
- a four-stage contact sheet.

## OCR limitation

The system correctly found all 38 rows and the required metadata on this sample. Printed Vietnamese OCR can still produce high-confidence diacritic substitutions, for example confusing visually similar marks. The generated cell crops and review overlay are therefore included for audit and correction. The handwritten `EXAM CODE` column is intentionally not used as the candidate number; the candidate number comes from the printed `No.` column.
