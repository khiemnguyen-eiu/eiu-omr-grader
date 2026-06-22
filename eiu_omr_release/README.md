# EIU 100-Question OMR System

This program processes one EIU OMR image or every supported image in a directory. It extracts:

- four-digit candidate number;
- three-digit exam code;
- answers for questions 1–100;
- blank, multiple-mark, uncertain, and confidence information;
- dark-pencil/black-pen and blue-pen marks.

It does **not** perform handwriting recognition.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
```

## Process one image

```bash
python run_omr.py \
  --input /path/to/page.png \
  --output /path/to/output
```

## Process a directory

```bash
python run_omr.py \
  --input /path/to/images \
  --output /path/to/output
```

Add `--recursive` to include subdirectories.

## Missing-corner recovery

The template includes a reference quadrilateral calculated from the three original successful sheets:

- `page_001.png`
- `page_002.png`
- `page_003.png`

The normalized mean and standard deviation are stored under `corner_reference_model` in `config/eiu_100q_template.json`.

When one or two marks are missing:

- with three real corners, the system estimates the remaining corner with an affine transform;
- with two real corners, it estimates the missing corners with a similarity transform preserving the learned reference shape;
- fewer than two real corners are rejected by default.

Inferred marks are orange in the corner diagnostic image and are recorded in JSON/CSV. Pages using inferred corners are marked `needs_review` by default, even when all OMR fields are readable.

To allow them to be reported as accepted:

```bash
python run_omr.py \
  --input /path/to/images \
  --output /path/to/output \
  --accept-inferred-corners
```

To disable this compromise and require real detected marks:

```bash
python run_omr.py \
  --input /path/to/images \
  --output /path/to/output \
  --disable-corner-inference
```

To require at least three real marks before inference:

```bash
python run_omr.py \
  --input /path/to/images \
  --output /path/to/output \
  --minimum-detected-corners 3
```

## Lowering the registration-mark score threshold

The default minimum registration-mark score is read from the template and is currently `0.58`.

A lower value accepts weaker, fragmented, or lightly printed mark candidates:

```bash
python run_omr.py \
  --input /path/to/images \
  --output /path/to/output \
  --mark-score-threshold 0.45
```

Use this carefully. A low threshold can accept scanner noise, clipped text, or page-border fragments as real marks. The default behavior is safer: accept strong marks and infer missing corners from the learned reference geometry.

## Rebuilding the learned corner shape

After processing a new set of clean sheets with four real detected marks, rebuild the reference model:

```bash
python tools/build_corner_reference.py \
  --json-dir /path/to/clean_output/json \
  --config config/eiu_100q_template.json \
  --update-config
```

Inferred pages are excluded from the model unless `--include-inferred` is explicitly supplied.

## Command-line options

```text
--input PATH                    One image or a directory
--output PATH                   Output directory
--config PATH                   Template configuration
--recursive                     Search subdirectories
--quiet                         Reduce per-page console output
--json-console                  Print the final batch summary as JSON
--mark-score-threshold 0..1     Minimum accepted corner-candidate score
--disable-corner-inference      Reject pages with missing corners
--minimum-detected-corners N    Require 2, 3, or 4 real corners
--accept-inferred-corners       Do not force inferred pages to needs_review
```

## Generated output

```text
output/
├── aligned_clean/    # Clean perspective-aligned pages
├── aligned/          # Aligned pages with destination targets highlighted
├── corners/          # Original pages with detected/inferred corners
├── diagnostics/      # Side-by-side corner and alignment diagnostic images
├── overlays/         # Aligned pages with OMR selections highlighted
├── json/             # Detailed per-page JSON
├── csv/              # Per-page one-row CSV
├── all_results.csv   # One row per page, Q1 ... Q100
├── process_summary.csv
├── process_summary.json
└── process_summary.md
```

## Diagnostic colors

Corner image:

- normal corner-specific colors: real detected marks;
- orange tilted cross and `INFERRED`: calculated corner positions;
- orange polygon: quadrilateral used for alignment.

OMR overlay:

- green: accepted dark/pencil/black mark;
- blue: accepted blue-pen mark;
- red: multiple marks;
- orange: uncertain/review annotation.

## Production caution

Before official grading, validate the system against manually transcribed ground truth containing clean marks, light marks, blue pen, erasures, blanks, multiple answers, cropped marks, blur, and perspective distortion. Inferred-corner pages should remain reviewable because their alignment depends partly on the learned reference shape rather than four directly observed marks.
