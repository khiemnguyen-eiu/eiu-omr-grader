# Validation Report

The extractor was run against all four attached files with:

```bash
python extract_answers.py /mnt/data \
  --format both \
  --output-dir sample_output \
  --expected-questions 100 \
  --strict
```

## Results

| Input | Exam code | Valid answers | Missing | Multiple | Conflicts | Complete |
|---|---:|---:|---:|---:|---:|---|
| Final01 DOCX | 123 | 100 | 0 | 0 | 0 | Yes |
| Final01 PDF | 123 | 100 | 0 | 0 | 0 | Yes |
| Final02 DOCX | 321 | 100 | 0 | 0 | 0 | Yes |
| Final02 PDF | 321 | 100 | 0 | 0 | 0 | Yes |

The answer maps extracted from each DOCX/PDF pair were compared question by question:

- Final01 DOCX vs PDF: identical for all 100 questions.
- Final02 DOCX vs PDF: identical for all 100 questions.

The core unit test suite also passed: 4 tests passed.
