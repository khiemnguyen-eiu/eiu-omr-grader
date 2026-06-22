from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .gradebook_service import combined_grade_rows, enriched_summary_rows
from .grading_service import detail_rows, summary_rows
from .models import GradeResult, Gradebook, RosterCandidate


def export_reports(
    results: list[GradeResult],
    output_dir: Path,
    roster: list[RosterCandidate] | None = None,
    gradebook: Gradebook | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "grade_summary.csv"
    detail_path = output_dir / "grade_details.csv"
    json_path = output_dir / "grade_results.json"

    _write_csv(summary_path, summary_rows(results))
    _write_csv(detail_path, detail_rows(results))
    json_path.write_text(
        json.dumps([asdict(result) for result in results], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    paths = {"summary_csv": summary_path, "details_csv": detail_path, "json": json_path}
    roster = roster or []
    if roster:
        enriched_path = output_dir / "grade_summary_with_roster.csv"
        _write_csv(enriched_path, enriched_summary_rows(results, roster))
        paths["summary_with_roster_csv"] = enriched_path
    if roster or gradebook:
        combined_path = output_dir / "gradebook_combined.csv"
        _write_csv(combined_path, combined_grade_rows(results, roster, gradebook))
        paths["combined_gradebook_csv"] = combined_path
    return paths


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

