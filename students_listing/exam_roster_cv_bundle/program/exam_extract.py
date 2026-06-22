#!/usr/bin/env python3
"""Computer-vision extractor for EIU exam candidate-list forms.

Features
--------
- Accepts a PDF, image, or a directory containing PDFs/images.
- Detects the student table from its line structure.
- Estimates the four table corners and perspective-aligns the whole page.
- Detects table columns and row bands.
- OCRs exam metadata and candidate information.
- Saves visual diagnostics for every major processing stage.
- Exports nested JSON, a flat CSV, metadata JSON, and a processing summary.

The implementation is deliberately template-aware but not pixel-hardcoded. It
uses normalized column ratios only as a fallback when one or more grid lines are
faint or broken.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from pytesseract import Output


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}

# Normalized vertical boundaries for this form:
# No. | IRN | FULL NAME | EXAM CODE | PAGE(S) | BOOK(S) | SIGNATURE | NOTE
EXPECTED_COLUMN_RATIOS = np.array(
    [0.000, 0.041, 0.155, 0.497, 0.575, 0.652, 0.746, 0.876, 1.000],
    dtype=np.float32,
)

DIGIT_TRANSLATION = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "Q": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "Z": "2",
        "z": "2",
        "S": "5",
        "s": "5",
        "G": "6",
        "B": "8",
    }
)


@dataclass
class OCRValue:
    text: str
    confidence: float


@dataclass
class ExamMetadata:
    exam_type: str = ""
    quarter: str = ""
    academic_year: str = ""
    course_name: str = ""
    course_code: str = ""
    date: str = ""
    time: str = ""
    duration: str = ""
    room: str = ""


@dataclass
class CandidateRecord:
    candidate_number: str
    irn: str
    full_name: str
    last_name: str
    first_name: str
    source_file: str
    source_page: int
    row_index_on_page: int
    candidate_number_confidence: float
    irn_confidence: float
    full_name_confidence: float
    candidate_number_inferred: bool = False
    review_required: bool = False
    review_reasons: list[str] = field(default_factory=list)


@dataclass
class PageSummary:
    source_file: str
    page_number: int
    table_detected: bool
    table_corners: list[list[float]]
    column_boundaries: list[int]
    row_boundaries: list[int]
    extracted_rows: int
    header_text_file: str
    output_directory: str
    elapsed_seconds: float
    warnings: list[str] = field(default_factory=list)


class ExtractionError(RuntimeError):
    pass


def configure_logging(output_dir: Path, verbose: bool) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("exam_roster_cv")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def natural_sort_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def discover_inputs(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported input type: {input_path.suffix}")
        return [input_path]
    files = [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files, key=natural_sort_key)


def render_pdf(pdf_path: Path, dpi: int) -> list[np.ndarray]:
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    images: list[np.ndarray] = []
    with fitz.open(pdf_path) as document:
        for page in document:
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
            images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return images


def load_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ExtractionError(f"OpenCV could not decode image: {path}")
    return image


def iter_source_pages(path: Path, dpi: int) -> Iterable[tuple[int, np.ndarray]]:
    if path.suffix.lower() == ".pdf":
        for index, image in enumerate(render_pdf(path, dpi), start=1):
            yield index, image
    else:
        yield 1, load_image(path)


def adaptive_binary(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )


def extract_line_masks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    binary = adaptive_binary(image)
    height, width = binary.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, width // 25), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, height // 45)))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    grid = cv2.bitwise_or(horizontal, vertical)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)
    return binary, horizontal, vertical, grid


def order_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    return np.array(
        [
            points[np.argmin(sums)],  # top-left
            points[np.argmin(diffs)],  # top-right
            points[np.argmax(sums)],  # bottom-right
            points[np.argmax(diffs)],  # bottom-left
        ],
        dtype=np.float32,
    )


def detect_table_corners(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    binary, horizontal, vertical, grid = extract_line_masks(image)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = image.shape[:2]

    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        width_ratio = w / width
        height_ratio = h / height
        if width_ratio < 0.50 or height_ratio < 0.055 or y < height * 0.12:
            continue
        rectangular_area = float(w * h)
        fill_ratio = cv2.contourArea(contour) / max(rectangular_area, 1.0)
        score = rectangular_area * (0.8 + min(fill_ratio, 1.0))
        candidates.append((score, contour))

    if not candidates:
        raise ExtractionError("Could not locate a sufficiently large table grid.")

    contour = max(candidates, key=lambda item: item[0])[1]
    perimeter = cv2.arcLength(contour, True)
    approximation = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
    if len(approximation) == 4:
        points = approximation.reshape(4, 2)
    else:
        points = cv2.boxPoints(cv2.minAreaRect(contour))
    return order_quad(points), binary, grid


def perspective_align_page(image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tl, tr, br, bl = corners
    x_left = int(round(min(tl[0], bl[0])))
    x_right = int(round(max(tr[0], br[0])))
    y_top = int(round(min(tl[1], tr[1])))
    y_bottom = int(round(max(bl[1], br[1])))

    target = np.array(
        [[x_left, y_top], [x_right, y_top], [x_right, y_bottom], [x_left, y_bottom]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    aligned = cv2.warpPerspective(
        image,
        transform,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return aligned, target, transform


def group_projection_positions(values: np.ndarray, threshold: float, max_gap: int = 2) -> list[int]:
    indexes = np.flatnonzero(values >= threshold)
    if indexes.size == 0:
        return []
    groups: list[list[int]] = [[int(indexes[0])]]
    for index in indexes[1:]:
        index = int(index)
        if index - groups[-1][-1] <= max_gap + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    positions = []
    for group in groups:
        weights = values[group]
        if np.sum(weights) > 0:
            position = int(round(np.average(group, weights=weights)))
        else:
            position = int(round(np.mean(group)))
        positions.append(position)
    return positions


def deduplicate_positions(positions: Sequence[int], minimum_spacing: int = 7) -> list[int]:
    result: list[int] = []
    for position in sorted(positions):
        if not result or position - result[-1] >= minimum_spacing:
            result.append(position)
        else:
            result[-1] = int(round((result[-1] + position) / 2))
    return result


def snap_columns_to_template(detected: Sequence[int], x_left: int, x_right: int) -> tuple[list[int], bool]:
    width = max(x_right - x_left, 1)
    expected = [int(round(x_left + ratio * width)) for ratio in EXPECTED_COLUMN_RATIOS]
    detected = list(detected)
    snapped: list[int] = []
    used_fallback = False
    tolerance = width * 0.035
    for target in expected:
        if detected:
            nearest = min(detected, key=lambda value: abs(value - target))
            if abs(nearest - target) <= tolerance:
                snapped.append(nearest)
                continue
        snapped.append(target)
        used_fallback = True
    snapped[0] = x_left
    snapped[-1] = x_right
    for index in range(1, len(snapped)):
        if snapped[index] <= snapped[index - 1] + 4:
            snapped[index] = snapped[index - 1] + max(5, int(width * 0.03))
            used_fallback = True
    return snapped, used_fallback


def detect_grid_boundaries(
    aligned: np.ndarray,
    table_corners: np.ndarray,
) -> tuple[list[int], list[int], np.ndarray, np.ndarray, bool]:
    x_left = max(0, int(np.floor(np.min(table_corners[:, 0]))))
    x_right = min(aligned.shape[1] - 1, int(np.ceil(np.max(table_corners[:, 0]))))
    y_top = max(0, int(np.floor(np.min(table_corners[:, 1]))))
    y_bottom = min(aligned.shape[0] - 1, int(np.ceil(np.max(table_corners[:, 1]))))
    roi = aligned[y_top : y_bottom + 1, x_left : x_right + 1]
    binary = adaptive_binary(roi)

    roi_height, roi_width = binary.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(50, roi_width // 20), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, roi_height // 12)))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

    horizontal_projection = horizontal.sum(axis=1) / 255.0
    vertical_projection = vertical.sum(axis=0) / 255.0

    y_positions: list[int] = []
    for fraction in (0.58, 0.45, 0.32, 0.20):
        y_positions = group_projection_positions(horizontal_projection, roi_width * fraction, max_gap=3)
        y_positions = deduplicate_positions(y_positions, minimum_spacing=8)
        if len(y_positions) >= 3:
            break

    x_positions: list[int] = []
    for fraction in (0.55, 0.40, 0.25, 0.12):
        x_positions = group_projection_positions(vertical_projection, roi_height * fraction, max_gap=3)
        x_positions = deduplicate_positions(x_positions, minimum_spacing=8)
        if len(x_positions) >= 7:
            break

    absolute_x = [x_left + value for value in x_positions]
    absolute_y = [y_top + value for value in y_positions]

    snapped_x, used_column_fallback = snap_columns_to_template(absolute_x, x_left, x_right)

    if not absolute_y or abs(absolute_y[0] - y_top) > 12:
        absolute_y.insert(0, y_top)
    if abs(absolute_y[-1] - y_bottom) > 12:
        absolute_y.append(y_bottom)
    absolute_y = deduplicate_positions(absolute_y, minimum_spacing=12)

    # Reject very small bands caused by text strokes or broken grid fragments.
    if len(absolute_y) >= 3:
        gaps = np.diff(absolute_y)
        median_gap = float(np.median(gaps[gaps > 10])) if np.any(gaps > 10) else 0.0
        if median_gap > 0:
            filtered = [absolute_y[0]]
            for position in absolute_y[1:]:
                if position - filtered[-1] >= median_gap * 0.45:
                    filtered.append(position)
            absolute_y = filtered

    if len(absolute_y) < 3:
        raise ExtractionError("Detected the table but could not recover enough horizontal row lines.")

    return snapped_x, absolute_y, horizontal, vertical, used_column_fallback


def add_white_border(image: np.ndarray, pixels: int = 12) -> np.ndarray:
    return cv2.copyMakeBorder(image, pixels, pixels, pixels, pixels, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def prepare_ocr_image(cell: np.ndarray, kind: str) -> np.ndarray:
    if cell.size == 0:
        return np.full((40, 120), 255, dtype=np.uint8)
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    if kind == "name":
        gray = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        return add_white_border(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 12)

    gray = cv2.resize(gray, None, fx=3.2, fy=3.2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return add_white_border(cv2.cvtColor(thresholded, cv2.COLOR_GRAY2BGR), 12)


def ocr_cell(cell: np.ndarray, kind: str, language: str) -> OCRValue:
    prepared = prepare_ocr_image(cell, kind)
    config = "--oem 3 --psm 7"
    ocr_language = language
    if kind in {"candidate", "irn"}:
        config += " -c tessedit_char_whitelist=0123456789"
        ocr_language = "eng"

    data = pytesseract.image_to_data(prepared, lang=ocr_language, config=config, output_type=Output.DICT)
    words: list[str] = []
    confidences: list[float] = []
    for text, confidence in zip(data.get("text", []), data.get("conf", [])):
        text = str(text).strip()
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            confidence_value = -1.0
        if text:
            words.append(text)
            if confidence_value >= 0:
                confidences.append(confidence_value)
    joined = " ".join(words).strip()
    confidence = float(np.mean(confidences)) if confidences else 0.0
    return OCRValue(joined, round(confidence, 2))


def clean_digits(text: str) -> str:
    translated = text.translate(DIGIT_TRANSLATION)
    return re.sub(r"\D", "", translated)


def clean_candidate_number(value: OCRValue) -> OCRValue:
    digits = clean_digits(value.text)
    match = re.search(r"\d{1,3}", digits)
    return OCRValue(match.group(0) if match else "", value.confidence)


def clean_irn(value: OCRValue) -> OCRValue:
    digits = clean_digits(value.text)
    matches = re.findall(r"\d{8,12}", digits)
    if matches:
        digits = max(matches, key=len)
    if len(digits) > 10:
        digits = digits[:10]
    return OCRValue(digits, value.confidence)


def clean_name(value: OCRValue) -> OCRValue:
    text = value.text.upper().replace("_", " ")
    text = re.sub(r"[^A-ZÀ-ỸĐ\-'. ]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip(" .-'\t\r\n")
    return OCRValue(text, value.confidence)


def split_vietnamese_name(full_name: str) -> tuple[str, str]:
    parts = full_name.split()
    if not parts:
        return "", ""
    if len(parts) == 1:
        return "", parts[0]
    return " ".join(parts[:-1]), parts[-1]


def crop_cell(image: np.ndarray, xs: Sequence[int], ys: Sequence[int], row_index: int, column_index: int) -> np.ndarray:
    x_padding = 5
    y_padding = 4
    x1 = max(0, xs[column_index] + x_padding)
    x2 = min(image.shape[1], xs[column_index + 1] - x_padding)
    y1 = max(0, ys[row_index] + y_padding)
    y2 = min(image.shape[0], ys[row_index + 1] - y_padding)
    return image[y1:y2, x1:x2]


def make_review_decision(candidate: OCRValue, irn: OCRValue, name: OCRValue, inferred: bool) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if inferred:
        reasons.append("candidate number was inferred")
    if not candidate.text:
        reasons.append("candidate number is missing")
    if len(irn.text) != 10:
        reasons.append("IRN is not 10 digits")
    if len(name.text.split()) < 2:
        reasons.append("full name has fewer than two tokens")
    if candidate.confidence < 45:
        reasons.append("low candidate-number OCR confidence")
    if irn.confidence < 55:
        reasons.append("low IRN OCR confidence")
    if name.confidence < 55:
        reasons.append("low full-name OCR confidence")
    return bool(reasons), reasons


def extract_candidates_from_page(
    aligned: np.ndarray,
    xs: Sequence[int],
    ys: Sequence[int],
    source_file: str,
    source_page: int,
    language: str,
    cells_dir: Path | None,
    logger: logging.Logger,
) -> list[CandidateRecord]:
    records: list[CandidateRecord] = []
    previous_candidate: int | None = None
    data_band_count = max(0, len(ys) - 2)
    logger.info("Page %d: OCRing %d candidate row bands", source_page, data_band_count)

    for row_index in range(1, len(ys) - 1):  # band 0 is the table header
        candidate_cell = crop_cell(aligned, xs, ys, row_index, 0)
        irn_cell = crop_cell(aligned, xs, ys, row_index, 1)
        name_cell = crop_cell(aligned, xs, ys, row_index, 2)

        candidate = clean_candidate_number(ocr_cell(candidate_cell, "candidate", language))
        irn = clean_irn(ocr_cell(irn_cell, "irn", language))
        name = clean_name(ocr_cell(name_cell, "name", language))

        # Empty bands may occur below a partial table on damaged scans.
        if not candidate.text and not irn.text and not name.text:
            continue

        inferred = False
        if not candidate.text and previous_candidate is not None and (irn.text or name.text):
            candidate = OCRValue(str(previous_candidate + 1), 0.0)
            inferred = True
        if candidate.text.isdigit():
            previous_candidate = int(candidate.text)

        last_name, first_name = split_vietnamese_name(name.text)
        review_required, review_reasons = make_review_decision(candidate, irn, name, inferred)
        records.append(
            CandidateRecord(
                candidate_number=candidate.text,
                irn=irn.text,
                full_name=name.text,
                last_name=last_name,
                first_name=first_name,
                source_file=source_file,
                source_page=source_page,
                row_index_on_page=row_index,
                candidate_number_confidence=candidate.confidence,
                irn_confidence=irn.confidence,
                full_name_confidence=name.confidence,
                candidate_number_inferred=inferred,
                review_required=review_required,
                review_reasons=review_reasons,
            )
        )

        if cells_dir is not None:
            cells_dir.mkdir(parents=True, exist_ok=True)
            label = candidate.text.zfill(3) if candidate.text else f"band_{row_index:03d}"
            cv2.imwrite(str(cells_dir / f"candidate_{label}.png"), candidate_cell)
            cv2.imwrite(str(cells_dir / f"irn_{label}.png"), irn_cell)
            cv2.imwrite(str(cells_dir / f"name_{label}.png"), name_cell)

        logger.debug(
            "Page %d row %d -> candidate=%r irn=%r name=%r",
            source_page,
            row_index,
            candidate.text,
            irn.text,
            name.text,
        )
    return records


def choose_best_header_ocr(header_roi: np.ndarray, language: str) -> str:
    gray = cv2.cvtColor(header_roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    variants = []
    for psm in (6, 11):
        text = pytesseract.image_to_string(gray, lang=f"eng+{language}" if language != "eng" else "eng", config=f"--oem 3 --psm {psm}")
        score = sum(keyword in text.upper() for keyword in ("EXAM", "QUARTER", "ACADEMIC", "COURSE", "DATE", "ROOM"))
        variants.append((score, len(text), text))
    return max(variants, key=lambda item: (item[0], item[1]))[2]


def normalize_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_academic_year(value: str) -> str:
    match = re.search(r"(20\d{2})\s*[-–—]\s*(20\d{2})", value)
    return f"{match.group(1)}-{match.group(2)}" if match else normalize_spaces(value)


def parse_header_text(text: str) -> ExamMetadata:
    flattened = normalize_spaces(text.replace("\n", " "))
    upper = flattened.upper()
    metadata = ExamMetadata()

    exam_patterns = [
        r"\b(FINAL\s+EXAM)\b",
        r"\b(MID(?:TERM|-TERM)\s+EXAM)\b",
        r"\b(MAKE\s*[- ]?UP\s+EXAM)\b",
        r"\b(PRACTICAL\s+EXAM)\b",
    ]
    for pattern in exam_patterns:
        match = re.search(pattern, upper)
        if match:
            metadata.exam_type = normalize_spaces(match.group(1).title())
            break

    match = re.search(r"QUARTER\s*[:.]?\s*(\d+)", upper)
    if match:
        metadata.quarter = match.group(1)

    match = re.search(r"ACADEMIC\s+YEAR\s*[:.]?\s*(20\d{2}\s*[-–—]\s*20\d{2})", upper)
    if match:
        metadata.academic_year = normalize_academic_year(match.group(1))

    match = re.search(
        r"COURSE\s+NAME\s*[:.]?\s*(.*?)\s*\(([A-Z]{2,}\s*\d{2,4})\)\s*(?:-|CREDIT|COURSE\s+REGISTRATION|DATE)",
        flattened,
        flags=re.IGNORECASE,
    )
    if match:
        metadata.course_name = normalize_spaces(match.group(1)).strip("-: ")
        metadata.course_code = normalize_spaces(match.group(2).upper())
    else:
        code_match = re.search(r"\(([A-Z]{2,}\s*\d{2,4})\)", upper)
        if code_match:
            metadata.course_code = normalize_spaces(code_match.group(1))
        name_match = re.search(r"COURSE\s+NAME\s*[:.]?\s*(.*?)(?:\(|COURSE\s+REGISTRATION|DATE)", flattened, flags=re.IGNORECASE)
        if name_match:
            metadata.course_name = normalize_spaces(name_match.group(1)).strip("-: ")

    date_match = re.search(r"(?:DATE|DATA)\s*[:.]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})", upper)
    if date_match:
        metadata.date = date_match.group(1).replace("-", "/")

    time_match = re.search(r"TIME\s*[:.]?\s*(\d{1,2}:\d{2})", upper)
    if time_match:
        metadata.time = time_match.group(1)

    duration_match = re.search(r"DURATION\s*[:.]?\s*(\d{1,3})", upper)
    if duration_match:
        metadata.duration = duration_match.group(1)

    room_match = re.search(r"ROOM\s*[:.]?\s*([A-Z0-9.\-]+)", upper)
    if room_match:
        metadata.room = room_match.group(1).rstrip(".")

    return metadata


def merge_metadata(page_metadata: Sequence[ExamMetadata]) -> ExamMetadata:
    fields = list(ExamMetadata.__dataclass_fields__.keys())
    result = ExamMetadata()
    for field_name in fields:
        values = [getattr(item, field_name) for item in page_metadata if getattr(item, field_name)]
        if not values:
            continue
        counts = Counter(values)
        max_count = max(counts.values())
        # In a tie, preserve the value from the earliest page.
        chosen = next(value for value in values if counts[value] == max_count)
        setattr(result, field_name, chosen)
    return result


def draw_corner_visualization(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    output = image.copy()
    integer_points = corners.astype(int)
    cv2.polylines(output, [integer_points], True, (0, 180, 0), 5, cv2.LINE_AA)
    labels = ("TL", "TR", "BR", "BL")
    colors = ((0, 0, 255), (255, 0, 0), (0, 165, 255), (255, 0, 255))
    for label, color, point in zip(labels, colors, integer_points):
        cv2.circle(output, tuple(point), 12, color, -1, cv2.LINE_AA)
        cv2.putText(output, label, (point[0] + 14, point[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3, cv2.LINE_AA)
    return output


def draw_grid_visualization(image: np.ndarray, xs: Sequence[int], ys: Sequence[int]) -> np.ndarray:
    output = image.copy()
    for index, x in enumerate(xs):
        cv2.line(output, (x, ys[0]), (x, ys[-1]), (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(output, f"C{index}", (x + 3, max(25, ys[0] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)
    for index, y in enumerate(ys):
        cv2.line(output, (xs[0], y), (xs[-1], y), (0, 160, 0), 2, cv2.LINE_AA)
        cv2.putText(output, f"R{index}", (max(2, xs[0] - 50), y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 2)
    return output


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_ocr_overlay(
    image: np.ndarray,
    xs: Sequence[int],
    ys: Sequence[int],
    records: Sequence[CandidateRecord],
) -> np.ndarray:
    """Draw cell boxes on the page and a readable OCR review panel at right."""
    page = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("RGBA")
    page_overlay = Image.new("RGBA", page.size, (255, 255, 255, 0))
    page_draw = ImageDraw.Draw(page_overlay)

    record_by_band = {record.row_index_on_page: record for record in records}
    for band_index in range(1, len(ys) - 1):
        record = record_by_band.get(band_index)
        if record is None:
            continue
        color = (230, 90, 0, 230) if record.review_required else (0, 155, 0, 225)
        for column_index in (0, 1, 2):
            page_draw.rectangle(
                [xs[column_index] + 2, ys[band_index] + 2, xs[column_index + 1] - 2, ys[band_index + 1] - 2],
                outline=color,
                width=4,
            )
        if record.review_required:
            page_draw.rectangle(
                [xs[-1] - 150, ys[band_index] + 4, xs[-1] - 4, ys[band_index + 1] - 4],
                fill=(255, 235, 215, 220),
                outline=color,
                width=2,
            )
            page_draw.text(
                (xs[-1] - 140, ys[band_index] + 8),
                "REVIEW",
                fill=(185, 55, 0, 255),
                font=get_font(max(13, int(image.shape[1] / 115))),
            )

    boxed_page = Image.alpha_composite(page, page_overlay).convert("RGB")

    panel_width = max(720, int(image.shape[1] * 0.43))
    canvas = Image.new("RGB", (boxed_page.width + panel_width, boxed_page.height), "white")
    canvas.paste(boxed_page, (0, 0))
    panel_draw = ImageDraw.Draw(canvas)
    title_font = get_font(max(25, int(image.shape[1] / 65)))
    body_font = get_font(max(20, int(image.shape[1] / 82)))
    small_font = get_font(max(16, int(image.shape[1] / 105)))

    panel_x = boxed_page.width
    panel_draw.rectangle([panel_x, 0, canvas.width - 1, canvas.height - 1], fill=(247, 247, 247), outline=(80, 80, 80), width=2)
    panel_draw.text((panel_x + 24, 24), "OCR REVIEW PANEL", fill=(20, 20, 20), font=title_font)
    panel_draw.text(
        (panel_x + 24, 68),
        "Green = accepted by validation; orange = check manually",
        fill=(70, 70, 70),
        font=small_font,
    )

    top = 112
    available_height = max(1, canvas.height - top - 20)
    line_height = max(52, min(78, available_height // max(len(records), 1)))
    for index, record in enumerate(records):
        y = top + index * line_height
        if y + line_height > canvas.height:
            break
        color = (230, 90, 0) if record.review_required else (0, 140, 0)
        background = (255, 236, 220) if record.review_required else (232, 248, 232)
        panel_draw.rounded_rectangle(
            [panel_x + 18, y, canvas.width - 18, y + line_height - 5],
            radius=8,
            fill=background,
            outline=color,
            width=2,
        )
        first_line = f"#{record.candidate_number:<3}  IRN {record.irn}"
        panel_draw.text((panel_x + 32, y + 5), first_line, fill=(15, 15, 15), font=body_font)
        panel_draw.text((panel_x + 32, y + 28), record.full_name, fill=(15, 15, 15), font=small_font)
        if record.review_required:
            panel_draw.text((canvas.width - 130, y + 6), "REVIEW", fill=color, font=small_font)

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def make_contact_sheet(items: Sequence[tuple[str, np.ndarray]], output_width: int = 1800) -> np.ndarray:
    """Create a compact 2-column overview of key diagnostic images."""
    columns = 2
    margin = 24
    caption_height = 48
    cell_width = (output_width - margin * (columns + 1)) // columns
    prepared: list[tuple[str, Image.Image]] = []
    max_cell_height = 0
    for caption, bgr in items:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        scale = cell_width / image.width
        resized = image.resize((cell_width, max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
        prepared.append((caption, resized))
        max_cell_height = max(max_cell_height, resized.height)
    rows = (len(prepared) + columns - 1) // columns
    sheet_height = margin + rows * (max_cell_height + caption_height + margin)
    sheet = Image.new("RGB", (output_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)
    font = get_font(28)
    for index, (caption, image) in enumerate(prepared):
        row = index // columns
        column = index % columns
        x = margin + column * (cell_width + margin)
        y = margin + row * (max_cell_height + caption_height + margin)
        sheet.paste(image, (x, y + caption_height))
        draw.text((x, y + 6), caption, fill=(20, 20, 20), font=font)
    return cv2.cvtColor(np.asarray(sheet), cv2.COLOR_RGB2BGR)

def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask)


def process_page(
    image: np.ndarray,
    source_path: Path,
    page_number: int,
    page_output_dir: Path,
    language: str,
    save_cell_crops: bool,
    logger: logging.Logger,
) -> tuple[ExamMetadata, list[CandidateRecord], PageSummary]:
    started = time.perf_counter()
    page_output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(page_output_dir / "01_input.png"), image)

    logger.info("Page %d: detecting the table grid", page_number)
    corners, binary, grid = detect_table_corners(image)
    save_mask(page_output_dir / "02_binary.png", binary)
    save_mask(page_output_dir / "03_grid_mask.png", grid)
    corner_visual = draw_corner_visualization(image, corners)
    cv2.imwrite(str(page_output_dir / "04_table_corners.png"), corner_visual)

    logger.info("Page %d: perspective-aligning the page from four table corners", page_number)
    aligned, _, _ = perspective_align_page(image, corners)
    cv2.imwrite(str(page_output_dir / "05_aligned.png"), aligned)

    aligned_corners, _, aligned_grid = detect_table_corners(aligned)
    save_mask(page_output_dir / "06_aligned_grid_mask.png", aligned_grid)
    xs, ys, horizontal, vertical, used_column_fallback = detect_grid_boundaries(aligned, aligned_corners)
    save_mask(page_output_dir / "07_horizontal_lines.png", horizontal)
    save_mask(page_output_dir / "08_vertical_lines.png", vertical)
    grid_visual = draw_grid_visualization(aligned, xs, ys)
    cv2.imwrite(str(page_output_dir / "09_row_column_detection.png"), grid_visual)

    table_top = min(ys)
    header_height = max(300, int(aligned.shape[0] * 0.19))
    header_y1 = max(0, table_top - header_height)
    header_x1 = max(0, xs[0] - 8)
    header_x2 = min(aligned.shape[1], xs[-1] + 8)
    header_roi = aligned[header_y1:table_top, header_x1:header_x2]
    cv2.imwrite(str(page_output_dir / "10_header_roi.png"), header_roi)

    logger.info("Page %d: OCRing exam metadata", page_number)
    header_text = choose_best_header_ocr(header_roi, language)
    header_text_path = page_output_dir / "10_header_ocr.txt"
    header_text_path.write_text(header_text, encoding="utf-8")
    metadata = parse_header_text(header_text)

    cells_dir = page_output_dir / "cells" if save_cell_crops else None
    records = extract_candidates_from_page(
        aligned,
        xs,
        ys,
        source_path.name,
        page_number,
        language,
        cells_dir,
        logger,
    )
    ocr_overlay = draw_ocr_overlay(aligned, xs, ys, records)
    cv2.imwrite(str(page_output_dir / "11_ocr_overlay.png"), ocr_overlay)
    contact_sheet = make_contact_sheet(
        [
            ("1. Detected table corners", corner_visual),
            ("2. Perspective-aligned page", aligned),
            ("3. Detected rows and columns", grid_visual),
            ("4. OCR locations and review panel", ocr_overlay),
        ]
    )
    cv2.imwrite(str(page_output_dir / "12_contact_sheet.jpg"), contact_sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    warnings: list[str] = []
    if used_column_fallback:
        warnings.append("One or more vertical grid lines were replaced with normalized template positions.")
    if any(record.review_required for record in records):
        warnings.append("Some candidate rows require manual OCR review; see 11_ocr_overlay.png and the CSV flags.")

    elapsed = time.perf_counter() - started
    summary = PageSummary(
        source_file=source_path.name,
        page_number=page_number,
        table_detected=True,
        table_corners=[[round(float(x), 2), round(float(y), 2)] for x, y in corners],
        column_boundaries=list(map(int, xs)),
        row_boundaries=list(map(int, ys)),
        extracted_rows=len(records),
        header_text_file=str(header_text_path.relative_to(page_output_dir.parents[2])),
        output_directory=str(page_output_dir.relative_to(page_output_dir.parents[2])),
        elapsed_seconds=round(elapsed, 3),
        warnings=warnings,
    )
    logger.info("Page %d: completed; %d rows extracted in %.2f s", page_number, len(records), elapsed)
    return metadata, records, summary


def deduplicate_records(records: Sequence[CandidateRecord]) -> list[CandidateRecord]:
    best: dict[tuple[str, str], CandidateRecord] = {}
    order: list[tuple[str, str]] = []
    for record in records:
        key = (record.candidate_number, record.irn)
        if key not in best:
            best[key] = record
            order.append(key)
            continue
        current = best[key]
        current_score = current.irn_confidence + current.full_name_confidence
        new_score = record.irn_confidence + record.full_name_confidence
        if new_score > current_score:
            best[key] = record
    result = [best[key] for key in order]
    result.sort(key=lambda record: (int(record.candidate_number) if record.candidate_number.isdigit() else 10**9, record.source_page))
    return result


def metadata_with_record(metadata: ExamMetadata, record: CandidateRecord) -> dict[str, Any]:
    return {
        **asdict(metadata),
        **asdict(record),
        "review_reasons": "; ".join(record.review_reasons),
    }


def export_results(
    output_dir: Path,
    metadata: ExamMetadata,
    records: Sequence[CandidateRecord],
    page_summaries: Sequence[PageSummary],
    input_files: Sequence[Path],
    elapsed_seconds: float,
) -> None:
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_files": [str(path) for path in input_files],
        "exam": asdict(metadata),
        "candidates": [asdict(record) for record in records],
        "pages": [asdict(summary) for summary in page_summaries],
    }
    (output_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "exam_metadata.json").write_text(json.dumps(asdict(metadata), ensure_ascii=False, indent=2), encoding="utf-8")

    csv_rows = [metadata_with_record(metadata, record) for record in records]
    if csv_rows:
        with (output_dir / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    else:
        (output_dir / "candidates.csv").write_text("", encoding="utf-8-sig")

    review_count = sum(record.review_required for record in records)
    summary = {
        "input_file_count": len(input_files),
        "page_count": len(page_summaries),
        "candidate_count": len(records),
        "rows_requiring_review": review_count,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "outputs": {
            "nested_json": "result.json",
            "metadata_json": "exam_metadata.json",
            "flat_csv": "candidates.csv",
            "diagnostic_images": "pages/<source>/page_XXX/",
            "log": "run.log",
        },
    }
    (output_dir / "processing_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def check_tesseract_language(language: str) -> None:
    available = set(pytesseract.get_languages(config=""))
    missing = [item for item in {language, "eng"} if item not in available]
    if missing:
        raise RuntimeError(
            f"Missing Tesseract language data: {', '.join(missing)}. "
            f"Available examples: {', '.join(sorted(available)[:12])}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect, align, OCR, and export EIU exam candidate-list forms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="PDF, image, or directory of PDFs/images")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--dpi", type=int, default=220, help="PDF rendering DPI")
    parser.add_argument("--ocr-language", default="vie", help="Tesseract language used for candidate names")
    parser.add_argument("--save-cell-crops", action="store_true", help="Save candidate-number, IRN, and name cell crops")
    parser.add_argument("--verbose", action="store_true", help="Show row-level debug information")
    parser.add_argument("--overwrite", action="store_true", help="Delete the output directory before processing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi < 120:
        print("ERROR: --dpi should be at least 120 for reliable OCR.", file=sys.stderr)
        return 2

    if args.output.exists() and any(args.output.iterdir()):
        if args.overwrite:
            shutil.rmtree(args.output)
        else:
            print(f"ERROR: output directory is not empty: {args.output}. Use --overwrite.", file=sys.stderr)
            return 2
    args.output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(args.output, args.verbose)

    started = time.perf_counter()
    try:
        check_tesseract_language(args.ocr_language)
        input_files = discover_inputs(args.input)
        if not input_files:
            raise FileNotFoundError("No supported PDF/image files were found.")
        logger.info("Discovered %d input file(s)", len(input_files))

        all_metadata: list[ExamMetadata] = []
        all_records: list[CandidateRecord] = []
        page_summaries: list[PageSummary] = []

        for file_index, source_path in enumerate(input_files, start=1):
            logger.info("Input %d/%d: %s", file_index, len(input_files), source_path)
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_path.stem).strip("_") or f"input_{file_index}"
            source_output = args.output / "pages" / safe_stem
            for page_number, image in iter_source_pages(source_path, args.dpi):
                page_output = source_output / f"page_{page_number:03d}"
                try:
                    metadata, records, summary = process_page(
                        image,
                        source_path,
                        page_number,
                        page_output,
                        args.ocr_language,
                        args.save_cell_crops,
                        logger,
                    )
                except Exception as page_error:
                    logger.exception("Page %d failed: %s", page_number, page_error)
                    page_output.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(page_output / "01_input.png"), image)
                    page_summaries.append(
                        PageSummary(
                            source_file=source_path.name,
                            page_number=page_number,
                            table_detected=False,
                            table_corners=[],
                            column_boundaries=[],
                            row_boundaries=[],
                            extracted_rows=0,
                            header_text_file="",
                            output_directory=str(page_output.relative_to(args.output)),
                            elapsed_seconds=0.0,
                            warnings=[str(page_error)],
                        )
                    )
                    continue
                all_metadata.append(metadata)
                all_records.extend(records)
                page_summaries.append(summary)

        if not any(summary.table_detected for summary in page_summaries):
            raise ExtractionError("No page could be processed successfully.")

        final_metadata = merge_metadata(all_metadata)
        final_records = deduplicate_records(all_records)
        elapsed = time.perf_counter() - started
        export_results(args.output, final_metadata, final_records, page_summaries, input_files, elapsed)

        review_count = sum(record.review_required for record in final_records)
        logger.info("Finished: %d candidate records from %d page(s)", len(final_records), len(page_summaries))
        logger.info("Rows marked for review: %d", review_count)
        logger.info("JSON: %s", args.output / "result.json")
        logger.info("CSV:  %s", args.output / "candidates.csv")
        logger.info("Total elapsed time: %.2f s", elapsed)
        return 0
    except Exception as error:
        logger.exception("Extraction failed: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
