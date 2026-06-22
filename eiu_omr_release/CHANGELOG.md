# Change Log

## Version 2

### Modified files

- `run_omr.py`
  - Added readable command-line progress and final summaries.
  - Added `--recursive`, `--quiet`, and `--json-console`.
  - Displays detected corners, rotation correction, ink counts, artifact paths, and timing.

- `omr_system/core.py`
  - Changed alignment to an axis-aligned centered destination rectangle.
  - Added registration quadrilateral validation and rotation metrics.
  - Added `aligned_clean` output.
  - Added color-aware blue-pen detection.
  - Added dark/blue ink information to JSON, CSV, overlays, and summaries.
  - Improved multiple-mark classification to avoid weak smudges being treated as second answers.
  - Added progress callback support and elapsed-time reporting.

- `config/eiu_100q_template.json`
  - Changed registration destinations to a centered rectangle.
  - Added alignment metadata.
  - Added blue-ink thresholds.
  - Added stronger multiple-mark conditions.

- `README.md`
  - Updated installation, command-line examples, output structure, alignment method, blue detection, and test results.

### Added files/directories

- `CHANGELOG.md`
- `test_output/`
- `test_run_console.txt`
- `test_input_blue/blue_pen_sample.png`
- `blue_pen_test_output/`
- `blue_pen_test_console.txt`

## Version 3

### Modified files

- `run_omr.py`
  - Added `--mark-score-threshold`.
  - Added `--disable-corner-inference`.
  - Added `--minimum-detected-corners`.
  - Added `--accept-inferred-corners`.
  - Console output now reports real versus inferred corners and the active mark threshold.

- `omr_system/core.py`
  - Registration marks are now attempted independently instead of failing on the first missing mark.
  - Added a broad candidate scorer whose final acceptance uses the configurable threshold.
  - Added two-corner similarity-transform inference.
  - Added three-corner affine-transform inference.
  - Inferred marks include method, source corners, confidence, and bounding-box metadata.
  - Geometry and alignment confidence are penalized when inferred corners are used.
  - Inferred pages default to `needs_review` rather than `rejected`.
  - JSON, CSV, process summaries, and diagnostic images now record inferred corners.

- `config/eiu_100q_template.json`
  - Updated to schema `1.2` and template version 3.
  - Added the normalized corner-shape model calculated from the original three images.
  - Added registration candidate score and corner-inference configuration.
  - Broadened the weak left-corner search regions.

- `README.md`
  - Added recovery behavior, threshold controls, command examples, and safety notes.

### Added files

- `tools/build_corner_reference.py`
  - Recalculates normalized mean/std corner geometry from successful per-page JSON files.
