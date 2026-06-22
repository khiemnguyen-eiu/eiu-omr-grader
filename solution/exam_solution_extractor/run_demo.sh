#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${1:-.}"
OUTPUT_DIR="${2:-demo_results}"

python extract_answers.py "$INPUT_DIR" \
  --format both \
  --output-dir "$OUTPUT_DIR" \
  --expected-questions 100 \
  --strict \
  --verbose
