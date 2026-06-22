#!/usr/bin/env bash
set -euo pipefail

python exam_extract.py \
  --input "SQTMD 458_C26061912570_rotated.pdf" \
  --output "exam_roster_output" \
  --dpi 220 \
  --ocr-language vie \
  --save-cell-crops \
  --overwrite
