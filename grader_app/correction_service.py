from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import QUESTION_COUNT, VALID_OPTIONS, normalize_option

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "eiu_omr_release" / "config" / "eiu_100q_template.json"


def apply_corrections(
    json_path: Path,
    candidate_number: str,
    exam_code: str,
    answers: dict[int, str | None],
    reviewer: str = "grader_app",
) -> Path:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    backup_path = json_path.with_suffix(".original.json")
    if not backup_path.exists():
        shutil.copy2(json_path, backup_path)

    data["candidate_number"] = _correct_digit_field(
        data.get("candidate_number") or {},
        candidate_number,
        expected_digits=4,
    )
    data["exam_code"] = _correct_digit_field(
        data.get("exam_code") or {},
        exam_code,
        expected_digits=3,
    )

    for question in range(1, QUESTION_COUNT + 1):
        selected = normalize_option(answers.get(question))
        item = (data.setdefault("answers", {})).setdefault(str(question), {"question": question})
        item["selected"] = selected
        item["question"] = question
        item["status"] = "single" if selected else "blank"
        item["marked_labels"] = [selected] if selected else []
        item["corrected"] = True

    _refresh_summary(data)
    data["overall_status"] = "accepted" if _is_complete(data) else "needs_review"
    data["validation"] = {
        **(data.get("validation") or {}),
        "candidate_number_valid": "?" not in str(candidate_number) and len(str(candidate_number)) == 4,
        "exam_code_valid": "?" not in str(exam_code) and len(str(exam_code)) == 3,
        "requires_manual_review": not _is_complete(data),
    }
    data["corrections"] = {
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer,
        "original_json": str(backup_path),
    }

    overlay_path = redraw_corrected_overlay(data, json_path)
    if overlay_path:
        data.setdefault("artifacts", {})["overlay_image"] = str(overlay_path)

    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return json_path


def redraw_corrected_overlay(data: dict[str, Any], json_path: Path) -> Path | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    artifacts = data.get("artifacts") or {}
    base_path = Path(artifacts.get("aligned_clean_image") or artifacts.get("aligned_image") or "")
    if not base_path.exists():
        source = Path(str(data.get("source_file") or ""))
        base_path = source if source.exists() else Path(artifacts.get("overlay_image") or "")
    if not base_path.exists():
        return None

    image = cv2.imread(str(base_path))
    if image is None:
        return None

    colors = {
        "single": (0, 180, 0),
        "blank": (255, 160, 0),
        "multiple": (0, 0, 255),
        "uncertain": (0, 180, 255),
    }
    for question_text, item in (data.get("answers") or {}).items():
        selected = item.get("selected")
        status = str(item.get("status") or "blank")
        centers = item.get("bubble_centers") or {}
        color = colors.get(status, (0, 180, 0))
        labels = [selected] if selected else item.get("marked_labels") or []
        for label in labels:
            center = centers.get(label)
            if not center:
                continue
            cv2.circle(image, (int(round(center[0])), int(round(center[1]))), 17, color, 3, cv2.LINE_AA)
            if selected == label:
                cv2.circle(image, (int(round(center[0])), int(round(center[1]))), 4, color, -1, cv2.LINE_AA)
        if not selected and centers:
            first = next(iter(centers.values()))
            cv2.putText(
                image,
                "BLANK",
                (int(first[0] - 18), int(first[1] - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                color,
                1,
                cv2.LINE_AA,
            )

    _draw_identity_overlay(image, data, cv2, np)

    header_height = 52
    canvas = np.full((image.shape[0] + header_height, image.shape[1], 3), 255, dtype=np.uint8)
    canvas[header_height:, :] = image
    header = (
        f"Corrected - Candidate: {(data.get('candidate_number') or {}).get('display_value', '?')}   "
        f"Exam: {(data.get('exam_code') or {}).get('display_value', '?')}"
    )
    cv2.putText(canvas, header, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA)

    current_overlay = artifacts.get("overlay_image")
    overlay_path = Path(str(current_overlay)) if current_overlay else json_path.parents[1] / "overlays" / f"{json_path.stem}_overlay.png"
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(overlay_path), canvas)
    return overlay_path


def _draw_identity_overlay(image: Any, data: dict[str, Any], cv2: Any, np: Any) -> None:
    if not TEMPLATE_PATH.exists():
        return
    config = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    identity = config.get("identity_grid") or {}
    roi = identity.get("roi") or []
    if len(roi) != 4:
        return
    x_clusters = int(identity.get("x_clusters") or 0)
    y_clusters = int(identity.get("y_clusters") or 0)
    if x_clusters < 2 or y_clusters < 2:
        return

    centers = _detect_identity_centers(image, identity, cv2, np)
    x0, y0, x1, y1 = [float(value) for value in roi]
    x_step = (x1 - x0) / (x_clusters - 1)
    y_step = (y1 - y0) / (y_clusters - 1)

    def center_for(column: int, digit: int) -> tuple[int, int]:
        if centers:
            return centers.get((column, digit), (int(round(x0 + column * x_step)), int(round(y0 + digit * y_step))))
        return (int(round(x0 + column * x_step)), int(round(y0 + digit * y_step)))

    def draw_field(field: dict[str, Any] | None, column_offset: int) -> None:
        if not field:
            return
        for index, digit_result in enumerate(field.get("digits") or []):
            column = column_offset + index
            selected = digit_result.get("selected")
            color = (255, 70, 20) if digit_result.get("ink_type") == "blue" else (0, 180, 0)
            if selected is not None and str(selected).isdigit():
                cv2.circle(image, center_for(column, int(selected)), 18, color, 3, cv2.LINE_AA)
                cv2.circle(image, center_for(column, int(selected)), 4, color, -1, cv2.LINE_AA)
                continue
            for marked in digit_result.get("marked_digits") or []:
                if str(marked).isdigit():
                    cv2.circle(image, center_for(column, int(marked)), 18, (0, 0, 255), 3, cv2.LINE_AA)

    draw_field(data.get("candidate_number"), 0)
    draw_field(data.get("exam_code"), int(identity.get("candidate_columns") or 4))


def _detect_identity_centers(
    image: Any,
    identity_config: dict[str, Any],
    cv2: Any,
    np: Any,
) -> dict[tuple[int, int], tuple[int, int]] | None:
    roi = identity_config.get("roi") or []
    if len(roi) != 4:
        return None
    x0, y0, x1, y1 = [int(round(float(value))) for value in roi]
    x0 = max(0, x0 - 12)
    y0 = max(0, y0 - 12)
    x1 = min(image.shape[1], x1 + 12)
    y1 = min(image.shape[0], y1 + 12)
    roi_image = image[y0:y1, x0:x1]
    if roi_image.size == 0:
        return None

    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    hough = identity_config.get("hough") or {}
    circles = None
    for param2 in (int(hough.get("param2") or 22), 18, 14, 10):
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=float(hough.get("dp") or 1.2),
            minDist=float(hough.get("min_dist") or 18),
            param1=float(hough.get("param1") or 100),
            param2=float(param2),
            minRadius=int(hough.get("min_radius") or 8),
            maxRadius=int(hough.get("max_radius") or 14) + 3,
        )
        if circles is not None and circles.shape[1] >= 45:
            break
    if circles is None:
        return None

    points = np.round(circles[0, :, :2]).astype(float)
    points[:, 0] += x0
    points[:, 1] += y0
    x_clusters = int(identity_config.get("x_clusters") or 7)
    y_clusters = int(identity_config.get("y_clusters") or 10)
    if len(points) < max(x_clusters, y_clusters):
        return None

    x_values = _cluster_axis(points[:, 0], x_clusters, cv2, np)
    y_values = _cluster_axis(points[:, 1], y_clusters, cv2, np)
    if x_values is None or y_values is None:
        return None
    return {
        (column, digit): (int(round(x_values[column])), int(round(y_values[digit])))
        for column in range(x_clusters)
        for digit in range(y_clusters)
    }


def _cluster_axis(values: Any, count: int, cv2: Any, np: Any) -> list[float] | None:
    if len(values) < count:
        return None
    samples = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 0.05)
    _compactness, _labels, centers = cv2.kmeans(samples, count, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    clustered = sorted(float(center[0]) for center in centers)
    if len(clustered) != count:
        return None
    return clustered


def _correct_digit_field(field: dict[str, Any], value: str, expected_digits: int) -> dict[str, Any]:
    text = str(value or "").strip()
    text = text[:expected_digits].rjust(expected_digits, "?")
    digits = []
    old_digits = field.get("digits") or []
    for index, char in enumerate(text):
        previous = old_digits[index] if index < len(old_digits) else {}
        digits.append(
            {
                **previous,
                "column": index,
                "selected": char if char.isdigit() else None,
                "status": "valid" if char.isdigit() else "invalid",
                "marked_digits": [char] if char.isdigit() else [],
                "corrected": True,
            }
        )
    return {**field, "value": text, "display_value": text, "digits": digits, "corrected": True}


def _refresh_summary(data: dict[str, Any]) -> None:
    blank: list[int] = []
    multiple: list[int] = []
    uncertain: list[int] = []
    single = 0
    for question in range(1, QUESTION_COUNT + 1):
        item = (data.get("answers") or {}).get(str(question), {})
        status = str(item.get("status") or "blank")
        if status == "single" and normalize_option(item.get("selected")):
            single += 1
        elif status == "multiple":
            multiple.append(question)
        elif status == "uncertain":
            uncertain.append(question)
        else:
            blank.append(question)
    data["summary"] = {
        **(data.get("summary") or {}),
        "total_questions": QUESTION_COUNT,
        "single_answer_count": single,
        "blank_count": len(blank),
        "multiple_mark_count": len(multiple),
        "uncertain_count": len(uncertain),
        "blank_questions": blank,
        "multiple_mark_questions": multiple,
        "uncertain_questions": uncertain,
    }


def _is_complete(data: dict[str, Any]) -> bool:
    candidate = (data.get("candidate_number") or {}).get("display_value", "")
    exam = (data.get("exam_code") or {}).get("display_value", "")
    return "?" not in candidate and "?" not in exam and len(candidate) == 4 and len(exam) == 3

