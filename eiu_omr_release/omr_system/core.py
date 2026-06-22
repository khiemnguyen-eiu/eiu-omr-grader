from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
CORNER_ORDER = ("top_left", "top_right", "bottom_right", "bottom_left")
ProgressCallback = Optional[Callable[[str, Mapping[str, Any]], None]]


class OMRProcessingError(RuntimeError):
    """Raised when a sheet cannot be processed reliably."""


@dataclass
class MarkDetection:
    name: str
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    confidence: float
    mode: str
    detected: bool = True
    inferred: bool = False
    inference_method: Optional[str] = None
    inferred_from: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        x, y, w, h = self.bbox
        return {
            "detected": bool(self.detected),
            "inferred": bool(self.inferred),
            "center": [round(self.center[0], 3), round(self.center[1], 3)],
            "bounding_box": {"x": x, "y": y, "width": w, "height": h},
            "confidence": round(float(self.confidence), 4),
            "mode": self.mode,
            "inference_method": self.inference_method,
            "inferred_from": list(self.inferred_from),
        }


@dataclass
class Bubble:
    x: float
    y: float
    radius: float
    score: float = 0.0


class OMRProcessor:
    """Template-based OMR processor for the EIU 100-question form."""

    def __init__(
        self,
        config_path: Path | str,
        *,
        mark_score_threshold: Optional[float] = None,
        allow_corner_inference: Optional[bool] = None,
        minimum_detected_corners: Optional[int] = None,
        accept_inferred_corners: bool = False,
    ):
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        size = self.config["aligned_size"]
        self.aligned_width = int(size["width"])
        self.aligned_height = int(size["height"])

        detection_cfg = self.config.get("registration_detection", {})
        configured_threshold = float(detection_cfg.get("minimum_candidate_score", 0.58))
        self.mark_score_threshold = (
            configured_threshold
            if mark_score_threshold is None
            else float(mark_score_threshold)
        )
        if not 0.0 <= self.mark_score_threshold <= 1.0:
            raise OMRProcessingError("mark_score_threshold must be between 0.0 and 1.0")

        configured_inference = bool(detection_cfg.get("allow_inference", True))
        self.allow_corner_inference = (
            configured_inference
            if allow_corner_inference is None
            else bool(allow_corner_inference)
        )
        configured_minimum = int(detection_cfg.get("minimum_detected_corners", 2))
        self.minimum_detected_corners = (
            configured_minimum
            if minimum_detected_corners is None
            else int(minimum_detected_corners)
        )
        if self.minimum_detected_corners not in (2, 3, 4):
            raise OMRProcessingError("minimum_detected_corners must be 2, 3, or 4")
        self.accept_inferred_corners = bool(accept_inferred_corners)

    @staticmethod
    def _emit(callback: ProgressCallback, event: str, payload: Mapping[str, Any]) -> None:
        if callback is not None:
            callback(event, payload)

    @staticmethod
    def list_images(input_path: Path | str, recursive: bool = False) -> List[Path]:
        input_path = Path(input_path).expanduser().resolve()
        if input_path.is_file():
            if input_path.suffix.lower() not in IMAGE_SUFFIXES:
                raise OMRProcessingError(f"Unsupported image type: {input_path}")
            return [input_path]
        if not input_path.is_dir():
            raise OMRProcessingError(f"Input path does not exist: {input_path}")

        iterator = input_path.rglob("*") if recursive else input_path.iterdir()
        images = sorted(
            p for p in iterator
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise OMRProcessingError(f"No supported images found in: {input_path}")
        return images

    def process_path(
        self,
        input_path: Path | str,
        output_dir: Path | str,
        *,
        recursive: bool = False,
        progress_callback: ProgressCallback = None,
    ) -> Dict[str, Any]:
        batch_started = time.perf_counter()
        output_dir = Path(output_dir).expanduser().resolve()
        dirs = {
            "corners": output_dir / "corners",
            "aligned_clean": output_dir / "aligned_clean",
            "aligned": output_dir / "aligned",
            "overlays": output_dir / "overlays",
            "diagnostics": output_dir / "diagnostics",
            "json": output_dir / "json",
            "csv": output_dir / "csv",
        }
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)

        images = self.list_images(input_path, recursive=recursive)
        self._emit(progress_callback, "batch_start", {
            "input": str(Path(input_path).resolve()),
            "output": str(output_dir.resolve()),
            "image_count": len(images),
            "recursive": recursive,
            "template_id": self.config.get("template_id"),
            "mark_score_threshold": self.mark_score_threshold,
            "allow_corner_inference": self.allow_corner_inference,
            "minimum_detected_corners": self.minimum_detected_corners,
            "accept_inferred_corners": self.accept_inferred_corners,
        })

        results: List[Dict[str, Any]] = []
        for index, image_path in enumerate(images, start=1):
            self._emit(progress_callback, "image_start", {
                "index": index,
                "total": len(images),
                "image": str(image_path),
                "name": image_path.name,
            })
            image_started = time.perf_counter()
            try:
                result = self.process_image(image_path, dirs)
            except Exception as exc:  # Preserve a batch summary even when one page fails.
                elapsed = time.perf_counter() - image_started
                result = {
                    "schema_version": self.config.get("schema_version", "1.0"),
                    "template_id": self.config.get("template_id"),
                    "document_id": image_path.stem,
                    "source_file": str(image_path),
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                    "processing": {"elapsed_seconds": round(elapsed, 3)},
                    "overall_status": "rejected",
                    "error": str(exc),
                    "summary": {
                        "single_answer_count": 0,
                        "blank_count": 0,
                        "multiple_mark_count": 0,
                        "uncertain_count": 0,
                        "blue_mark_count": 0,
                        "dark_mark_count": 0,
                    },
                }
                self._write_json(dirs["json"] / f"{image_path.stem}.json", result)
                self._write_page_csv(dirs["csv"] / f"{image_path.stem}.csv", result)
            results.append(result)
            self._emit(progress_callback, "image_done", {
                "index": index,
                "total": len(images),
                "result": result,
                "elapsed_seconds": (result.get("processing") or {}).get("elapsed_seconds"),
            })

        aggregate = self._write_batch_outputs(output_dir, results)
        aggregate["elapsed_seconds"] = round(time.perf_counter() - batch_started, 3)
        self._write_json(output_dir / "process_summary.json", aggregate)
        self._emit(progress_callback, "batch_done", aggregate)
        return aggregate

    def process_image(self, image_path: Path, dirs: Mapping[str, Path]) -> Dict[str, Any]:
        started = time.perf_counter()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OMRProcessingError(f"OpenCV could not read image: {image_path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        marks = self._detect_registration_marks(gray)
        geometry = self._validate_registration_geometry(marks, image.shape[1], image.shape[0])
        corner_debug = self._draw_corner_detection(image, marks)
        corner_path = dirs["corners"] / f"{image_path.stem}_corners.png"
        cv2.imwrite(str(corner_path), corner_debug)

        aligned, homography, alignment_meta = self._align(image, marks, geometry)
        aligned_clean_path = dirs["aligned_clean"] / f"{image_path.stem}_aligned_clean.png"
        cv2.imwrite(str(aligned_clean_path), aligned)

        aligned_marked = self._draw_aligned_targets(aligned)
        aligned_path = dirs["aligned"] / f"{image_path.stem}_aligned.png"
        cv2.imwrite(str(aligned_path), aligned_marked)

        alignment_debug = self._make_alignment_debug(corner_debug, aligned_marked)
        diagnostics_path = dirs["diagnostics"] / f"{image_path.stem}_alignment_debug.png"
        cv2.imwrite(str(diagnostics_path), alignment_debug)

        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        answer_grid, answer_grid_meta = self._detect_answer_grid(aligned_gray)
        identity_grid, identity_grid_meta = self._detect_identity_grid(aligned_gray)

        answers = self._read_answers(aligned, answer_grid)
        candidate_number = self._read_digit_columns(aligned, identity_grid[:4], "candidate_number")
        exam_code = self._read_digit_columns(aligned, identity_grid[4:], "exam_code")

        overlay = self._draw_omr_overlay(aligned, answer_grid, answers, identity_grid, candidate_number, exam_code)
        overlay_path = dirs["overlays"] / f"{image_path.stem}_overlay.png"
        cv2.imwrite(str(overlay_path), overlay)

        answer_values = {str(item["question"]): item for item in answers}
        blank_questions = [item["question"] for item in answers if item["status"] == "blank"]
        multiple_questions = [item["question"] for item in answers if item["status"] == "multiple"]
        uncertain_questions = [item["question"] for item in answers if item["status"] == "uncertain"]
        single_count = sum(item["status"] == "single" for item in answers)
        blue_mark_count = sum(item.get("ink_type") == "blue" for item in answers if item["status"] == "single")
        dark_mark_count = sum(item.get("ink_type") == "dark" for item in answers if item["status"] == "single")

        detected_corner_names = [name for name, mark in marks.items() if mark.detected]
        inferred_corner_names = [name for name, mark in marks.items() if mark.inferred]
        alignment_confidence = float(np.mean([mark.confidence for mark in marks.values()]))
        alignment_confidence *= float(geometry["geometry_confidence"])
        requires_review = bool(
            candidate_number["status"] != "valid"
            or exam_code["status"] != "valid"
            or multiple_questions
            or uncertain_questions
            or (inferred_corner_names and not self.accept_inferred_corners)
        )
        overall_status = "needs_review" if requires_review else "accepted"
        elapsed = time.perf_counter() - started

        result: Dict[str, Any] = {
            "schema_version": self.config.get("schema_version", "1.0"),
            "template_id": self.config.get("template_id"),
            "document_id": image_path.stem,
            "source_file": str(image_path),
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "processing": {
                "elapsed_seconds": round(elapsed, 3),
                "original_image_size": {"width": image.shape[1], "height": image.shape[0]},
                "aligned_image_size": {"width": self.aligned_width, "height": self.aligned_height},
                "answer_circle_count": answer_grid_meta["circle_count"],
                "answer_grid_intersections": answer_grid_meta["grid_intersections"],
                "identity_circle_count": identity_grid_meta["circle_count"],
                "identity_grid_intersections": identity_grid_meta["grid_intersections"],
                "ink_detection": {
                    "supports_dark_marks": True,
                    "supports_blue_marks": True,
                    "blue_answer_marks": int(blue_mark_count),
                    "dark_answer_marks": int(dark_mark_count),
                },
            },
            "alignment": {
                "status": "success",
                "confidence": round(alignment_confidence, 4),
                "registration_marks": {name: marks[name].as_dict() for name in CORNER_ORDER},
                "detected_corner_count": len(detected_corner_names),
                "inferred_corner_count": len(inferred_corner_names),
                "detected_corners": detected_corner_names,
                "inferred_corners": inferred_corner_names,
                "corner_inference_used": bool(inferred_corner_names),
                "mark_score_threshold": round(float(self.mark_score_threshold), 4),
                "geometry": geometry,
                "correction": alignment_meta,
                "homography": [[round(float(v), 8) for v in row] for row in homography.tolist()],
            },
            "candidate_number": candidate_number,
            "exam_code": exam_code,
            "answers": answer_values,
            "summary": {
                "total_questions": 100,
                "single_answer_count": int(single_count),
                "blank_count": len(blank_questions),
                "multiple_mark_count": len(multiple_questions),
                "uncertain_count": len(uncertain_questions),
                "blue_mark_count": int(blue_mark_count),
                "dark_mark_count": int(dark_mark_count),
                "blank_questions": blank_questions,
                "multiple_mark_questions": multiple_questions,
                "uncertain_questions": uncertain_questions,
            },
            "validation": {
                "all_registration_marks_detected": len(detected_corner_names) == 4,
                "all_registration_marks_available": len(marks) == 4,
                "corner_inference_used": bool(inferred_corner_names),
                "alignment_valid": True,
                "candidate_number_valid": candidate_number["status"] == "valid",
                "exam_code_valid": exam_code["status"] == "valid",
                "requires_manual_review": requires_review,
            },
            "artifacts": {
                "corner_detection_image": str(corner_path),
                "aligned_clean_image": str(aligned_clean_path),
                "aligned_image": str(aligned_path),
                "overlay_image": str(overlay_path),
                "alignment_debug_image": str(diagnostics_path),
            },
            "overall_status": overall_status,
        }

        json_path = dirs["json"] / f"{image_path.stem}.json"
        csv_path = dirs["csv"] / f"{image_path.stem}.csv"
        result["artifacts"]["json"] = str(json_path)
        result["artifacts"]["csv"] = str(csv_path)
        self._write_json(json_path, result)
        self._write_page_csv(csv_path, result)
        return result

    def _detect_registration_marks(self, gray: np.ndarray) -> Dict[str, MarkDetection]:
        """Detect all available marks and infer missing ones from the reference shape.

        The reference quadrilateral is the mean normalized mark geometry measured from
        the three original, successfully processed sheets.  If two or three marks are
        available, a similarity or affine transform maps that reference shape into the
        current scan and supplies the missing positions.
        """
        marks: Dict[str, MarkDetection] = {}
        failures: Dict[str, str] = {}
        for name in CORNER_ORDER:
            spec = self.config["registration_search"][name]
            try:
                if spec["mode"] == "fragmented":
                    marks[name] = self._detect_fragmented_mark(gray, name, spec)
                else:
                    marks[name] = self._detect_solid_mark(gray, name, spec)
            except OMRProcessingError as exc:
                failures[name] = str(exc)

        missing = [name for name in CORNER_ORDER if name not in marks]
        if missing:
            if not self.allow_corner_inference:
                details = "; ".join(f"{name}: {failures.get(name, 'not found')}" for name in missing)
                raise OMRProcessingError(f"Missing registration marks and inference is disabled: {details}")
            if len(marks) < self.minimum_detected_corners:
                found = ", ".join(marks) if marks else "none"
                details = "; ".join(f"{name}: {failures.get(name, 'not found')}" for name in missing)
                raise OMRProcessingError(
                    f"Only {len(marks)} registration mark(s) detected ({found}); "
                    f"at least {self.minimum_detected_corners} are required for inference. {details}"
                )
            marks.update(self._infer_missing_marks(gray.shape, marks, missing))

        return {name: marks[name] for name in CORNER_ORDER}

    @staticmethod
    def _roi_pixels(gray: np.ndarray, roi_fraction: Sequence[float]) -> Tuple[int, int, int, int]:
        height, width = gray.shape
        x1 = int(round(float(roi_fraction[0]) * width))
        y1 = int(round(float(roi_fraction[1]) * height))
        x2 = int(round(float(roi_fraction[2]) * width))
        y2 = int(round(float(roi_fraction[3]) * height))
        return x1, y1, x2, y2

    def _candidate_threshold(self, spec: Mapping[str, Any]) -> float:
        multiplier = float(spec.get("score_threshold_multiplier", 1.0))
        return max(0.0, min(1.0, self.mark_score_threshold * multiplier))

    def _detect_solid_mark(self, gray: np.ndarray, name: str, spec: Mapping[str, Any]) -> MarkDetection:
        height, width = gray.shape
        x1, y1, x2, y2 = self._roi_pixels(gray, spec["roi"])
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            raise OMRProcessingError(f"Empty registration-mark search area: {name}")

        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        )
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
        expected_x = float(spec["expected"][0]) * width
        expected_y = float(spec["expected"][1]) * height
        expected_area = float(spec.get("expected_area", 220.0)) * (width * height) / (1191.0 * 1684.0)
        expected_aspect = float(spec.get("expected_aspect", 2.85))
        best: Optional[Tuple[float, MarkDetection]] = None

        for index in range(1, count):
            x, y, w, h, area = [int(v) for v in stats[index]]
            if h <= 0 or w <= 0:
                continue
            aspect = w / h
            fill = area / max(1.0, float(w * h))
            # Broad gates intentionally retain broken or lightly printed marks.  The
            # user-adjustable score threshold performs the final acceptance decision.
            if not (8 <= area <= 1200 and 0.35 <= aspect <= 10.0 and fill >= 0.08):
                continue

            cx = float(centroids[index][0] + x1)
            cy = float(centroids[index][1] + y1)
            position_distance = math.hypot((cx - expected_x) / width, (cy - expected_y) / height)
            position_score = math.exp(-position_distance / 0.018)
            aspect_score = math.exp(-abs(math.log(max(aspect, 1e-6) / expected_aspect)))
            size_score = math.exp(-abs(math.log(max(float(area), 1.0) / max(expected_area, 1.0))))
            fill_score = min(1.0, fill / 0.80)
            component_pixels = gray[y1 + y:y1 + y + h, x1 + x:x1 + x + w][labels[y:y + h, x:x + w] == index]
            darkness_score = 0.0 if component_pixels.size == 0 else float(1.0 - np.mean(component_pixels) / 255.0)

            score = (
                0.34 * position_score
                + 0.18 * aspect_score
                + 0.15 * size_score
                + 0.18 * fill_score
                + 0.15 * darkness_score
            )
            detection = MarkDetection(
                name,
                (cx, cy),
                (x + x1, y + y1, w, h),
                min(1.0, score),
                "solid",
            )
            if best is None or score > best[0]:
                best = (score, detection)

        threshold = self._candidate_threshold(spec)
        if best is None:
            raise OMRProcessingError(f"Could not find a registration-mark candidate: {name}")
        if best[0] < threshold:
            raise OMRProcessingError(
                f"Best registration-mark candidate for {name} scored {best[0]:.3f}, "
                f"below threshold {threshold:.3f}"
            )
        return best[1]

    def _detect_fragmented_mark(self, gray: np.ndarray, name: str, spec: Mapping[str, Any]) -> MarkDetection:
        height, width = gray.shape
        x1, y1, x2, y2 = self._roi_pixels(gray, spec["roi"])
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            raise OMRProcessingError(f"Empty fragmented-mark search area: {name}")

        dark_limit = int(spec.get("dark_pixel_limit", 205))
        dark_y, dark_x = np.where(roi < dark_limit)
        if len(dark_x) < 8:
            raise OMRProcessingError(f"Could not find enough dark pixels for fragmented mark: {name}")

        expected_x = float(spec["expected"][0]) * width
        expected_y = float(spec["expected"][1]) * height
        # Prefer pixels close to the expected reference position.  This suppresses the
        # answer-table border and scanner edge when the printed mark is clipped.
        dx = (dark_x + x1 - expected_x) / max(1.0, width)
        dy = (dark_y + y1 - expected_y) / max(1.0, height)
        distances = np.sqrt(dx * dx + dy * dy)
        keep = distances <= float(spec.get("maximum_normalized_distance", 0.026))
        if int(np.count_nonzero(keep)) >= 8:
            selected_x = dark_x[keep]
            selected_y = dark_y[keep]
        else:
            selected_x = dark_x
            selected_y = dark_y

        cx = float(np.median(selected_x) + x1)
        cy = float(np.median(selected_y) + y1)
        bx1 = int(selected_x.min() + x1)
        by1 = int(selected_y.min() + y1)
        bx2 = int(selected_x.max() + x1)
        by2 = int(selected_y.max() + y1)
        bbox_area = max(1, (bx2 - bx1 + 1) * (by2 - by1 + 1))
        density = min(1.0, len(selected_x) / 70.0)
        compactness = min(1.0, len(selected_x) / bbox_area / 0.45)
        position_distance = math.hypot((cx - expected_x) / width, (cy - expected_y) / height)
        position_score = math.exp(-position_distance / 0.020)
        darkness_score = float(1.0 - np.mean(roi[selected_y, selected_x]) / 255.0)
        confidence = (
            0.45 * position_score
            + 0.22 * density
            + 0.18 * compactness
            + 0.15 * darkness_score
        )
        threshold = self._candidate_threshold(spec)
        if confidence < threshold:
            raise OMRProcessingError(
                f"Fragmented registration-mark candidate for {name} scored {confidence:.3f}, "
                f"below threshold {threshold:.3f}"
            )
        return MarkDetection(
            name,
            (cx, cy),
            (bx1, by1, max(1, bx2 - bx1 + 1), max(1, by2 - by1 + 1)),
            min(1.0, confidence),
            "fragmented",
        )

    def _reference_corner_points(self, image_width: int, image_height: int) -> Dict[str, np.ndarray]:
        model = self.config.get("corner_reference_model", {})
        normalized = model.get("normalized_centers")
        if not normalized:
            normalized = {
                name: self.config["registration_search"][name]["expected"]
                for name in CORNER_ORDER
            }
        return {
            name: np.asarray(
                [float(normalized[name][0]) * image_width, float(normalized[name][1]) * image_height],
                dtype=np.float64,
            )
            for name in CORNER_ORDER
        }

    def _infer_missing_marks(
        self,
        gray_shape: Sequence[int],
        detected_marks: Mapping[str, MarkDetection],
        missing_names: Sequence[str],
    ) -> Dict[str, MarkDetection]:
        image_height, image_width = int(gray_shape[0]), int(gray_shape[1])
        reference = self._reference_corner_points(image_width, image_height)
        known_names = [name for name in CORNER_ORDER if name in detected_marks]
        reference_known = np.asarray([reference[name] for name in known_names], dtype=np.float64)
        observed_known = np.asarray([detected_marks[name].center for name in known_names], dtype=np.float64)

        if len(known_names) >= 3:
            # Any three corners are non-collinear.  An affine map preserves the measured
            # skew/perspective pattern of the reference sheets while fitting all known marks.
            affine = cv2.getAffineTransform(
                reference_known[:3].astype(np.float32),
                observed_known[:3].astype(np.float32),
            ).astype(np.float64)
            method = "reference_affine_from_3_corners"
        elif len(known_names) == 2:
            ref_vector = reference_known[1] - reference_known[0]
            obs_vector = observed_known[1] - observed_known[0]
            ref_length = float(np.linalg.norm(ref_vector))
            obs_length = float(np.linalg.norm(obs_vector))
            if ref_length < 1.0 or obs_length < 1.0:
                raise OMRProcessingError("Detected corner pair is too close for reliable inference")
            scale = obs_length / ref_length
            ref_angle = math.atan2(float(ref_vector[1]), float(ref_vector[0]))
            obs_angle = math.atan2(float(obs_vector[1]), float(obs_vector[0]))
            angle = obs_angle - ref_angle
            cosine, sine = math.cos(angle), math.sin(angle)
            linear = scale * np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
            translation = observed_known[0] - linear @ reference_known[0]
            affine = np.column_stack([linear, translation])
            method = "reference_similarity_from_2_corners"
        else:
            raise OMRProcessingError("At least two detected corners are required for inference")

        detection_cfg = self.config.get("registration_detection", {})
        base_confidence = float(detection_cfg.get("inferred_corner_confidence", 0.58))
        mean_detected_confidence = float(np.mean([detected_marks[name].confidence for name in known_names]))
        inferred_confidence = min(base_confidence, mean_detected_confidence * 0.75)
        reference_size = self.config.get("corner_reference_model", {}).get("reference_mark_size", [26, 10])
        box_w = max(8, int(round(float(reference_size[0]) * image_width / 1191.0)))
        box_h = max(5, int(round(float(reference_size[1]) * image_height / 1684.0)))

        inferred: Dict[str, MarkDetection] = {}
        for name in missing_names:
            point = affine[:, :2] @ reference[name] + affine[:, 2]
            x, y = float(point[0]), float(point[1])
            if not (-0.05 * image_width <= x <= 1.05 * image_width and -0.05 * image_height <= y <= 1.05 * image_height):
                raise OMRProcessingError(f"Inferred corner {name} lies outside the plausible image area: {(x, y)}")
            x = min(max(x, 0.0), image_width - 1.0)
            y = min(max(y, 0.0), image_height - 1.0)
            bx = int(round(x - box_w / 2))
            by = int(round(y - box_h / 2))
            inferred[name] = MarkDetection(
                name=name,
                center=(x, y),
                bbox=(bx, by, box_w, box_h),
                confidence=inferred_confidence,
                mode="inferred_reference_shape",
                detected=False,
                inferred=True,
                inference_method=method,
                inferred_from=tuple(known_names),
            )
        return inferred

    def _validate_registration_geometry(
        self,
        marks: Mapping[str, MarkDetection],
        image_width: int,
        image_height: int,
    ) -> Dict[str, Any]:
        points = np.asarray([marks[name].center for name in CORNER_ORDER], dtype=np.float32)
        contour = points.reshape((-1, 1, 2))
        convex = bool(cv2.isContourConvex(contour))
        area = float(abs(cv2.contourArea(contour)))
        coverage = area / max(1.0, float(image_width * image_height))

        tl, tr, br, bl = points
        top_width = float(np.linalg.norm(tr - tl))
        bottom_width = float(np.linalg.norm(br - bl))
        left_height = float(np.linalg.norm(bl - tl))
        right_height = float(np.linalg.norm(br - tr))
        width_ratio = top_width / max(bottom_width, 1e-6)
        height_ratio = left_height / max(right_height, 1e-6)
        rotation_degrees = math.degrees(
            math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0]))
        )
        bottom_rotation = math.degrees(
            math.atan2(float(br[1] - bl[1]), float(br[0] - bl[0]))
        )
        rotation_degrees = (rotation_degrees + bottom_rotation) / 2.0

        if not convex:
            raise OMRProcessingError("Registration marks do not form a convex page quadrilateral")
        if coverage < 0.55:
            raise OMRProcessingError(
                f"Registration-mark quadrilateral is too small ({coverage:.3f} page coverage)"
            )
        if not (0.55 <= width_ratio <= 1.80):
            raise OMRProcessingError(
                f"Registration-mark top/bottom width ratio is implausible: {width_ratio:.3f}"
            )
        if not (0.55 <= height_ratio <= 1.80):
            raise OMRProcessingError(
                f"Registration-mark left/right height ratio is implausible: {height_ratio:.3f}"
            )

        coverage_score = min(1.0, coverage / 0.82)
        width_score = math.exp(-abs(math.log(max(width_ratio, 1e-6))))
        height_score = math.exp(-abs(math.log(max(height_ratio, 1e-6))))
        geometry_confidence = 0.45 * coverage_score + 0.275 * width_score + 0.275 * height_score
        inferred_names = [name for name, mark in marks.items() if mark.inferred]
        detected_names = [name for name, mark in marks.items() if mark.detected]
        inference_penalty = float(
            self.config.get("registration_detection", {}).get("geometry_penalty_per_inferred_corner", 0.12)
        )
        geometry_confidence *= max(0.35, 1.0 - inference_penalty * len(inferred_names))
        center = np.mean(points, axis=0)

        return {
            "convex": convex,
            "quadrilateral_area": round(area, 3),
            "coverage_ratio": round(coverage, 4),
            "top_width": round(top_width, 3),
            "bottom_width": round(bottom_width, 3),
            "left_height": round(left_height, 3),
            "right_height": round(right_height, 3),
            "top_bottom_width_ratio": round(width_ratio, 4),
            "left_right_height_ratio": round(height_ratio, 4),
            "rotation_degrees": round(rotation_degrees, 4),
            "source_center": [round(float(center[0]), 3), round(float(center[1]), 3)],
            "detected_corner_count": len(detected_names),
            "inferred_corner_count": len(inferred_names),
            "inferred_corners": inferred_names,
            "geometry_confidence": round(float(geometry_confidence), 4),
        }

    def _align(
        self,
        image: np.ndarray,
        marks: Mapping[str, MarkDetection],
        geometry: Mapping[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        source = np.float32([marks[name].center for name in CORNER_ORDER])
        targets = self.config["registration_targets"]
        destination = np.float32([targets[name] for name in CORNER_ORDER])

        # The destination points form an axis-aligned rectangle with equal opposite
        # margins. Mapping the detected quadrilateral to this rectangle removes
        # rotation/perspective and centers the form on the output canvas.
        homography = cv2.getPerspectiveTransform(source, destination)
        aligned = cv2.warpPerspective(
            image,
            homography,
            (self.aligned_width, self.aligned_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        destination_center = np.mean(destination, axis=0)
        source_center = np.mean(source, axis=0)
        correction = {
            "source_rotation_degrees": round(float(geometry["rotation_degrees"]), 4),
            "applied_rotation_degrees": round(float(-geometry["rotation_degrees"]), 4),
            "source_center": [round(float(source_center[0]), 3), round(float(source_center[1]), 3)],
            "destination_center": [round(float(destination_center[0]), 3), round(float(destination_center[1]), 3)],
            "centered": True,
            "destination_rectangle": {
                "left": round(float(destination[0][0]), 3),
                "top": round(float(destination[0][1]), 3),
                "right": round(float(destination[1][0]), 3),
                "bottom": round(float(destination[2][1]), 3),
            },
        }
        return aligned, homography, correction

    def _detect_answer_grid(self, gray: np.ndarray) -> Tuple[List[List[Bubble]], Dict[str, int]]:
        spec = self.config["answer_grid"]
        x1, y1, x2, y2 = [int(v) for v in spec["roi"]]
        circles = self._hough_circles(gray[y1:y2, x1:x2], spec["hough"], x1, y1)
        grid, intersections = self._circles_to_grid(circles, int(spec["x_clusters"]), int(spec["y_clusters"]))
        # Return columns first: grid[x_column][row].
        return grid, {"circle_count": len(circles), "grid_intersections": intersections}

    def _detect_identity_grid(self, gray: np.ndarray) -> Tuple[List[List[Bubble]], Dict[str, int]]:
        spec = self.config["identity_grid"]
        x1, y1, x2, y2 = [int(v) for v in spec["roi"]]
        circles = self._hough_circles(gray[y1:y2, x1:x2], spec["hough"], x1, y1)
        grid, intersections = self._circles_to_grid(circles, int(spec["x_clusters"]), int(spec["y_clusters"]))
        return grid, {"circle_count": len(circles), "grid_intersections": intersections}

    @staticmethod
    def _hough_circles(roi: np.ndarray, params: Mapping[str, Any], offset_x: int, offset_y: int) -> List[Bubble]:
        blurred = cv2.medianBlur(roi, 5)
        detected = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=float(params["dp"]),
            minDist=float(params["min_dist"]),
            param1=float(params["param1"]),
            param2=float(params["param2"]),
            minRadius=int(params["min_radius"]),
            maxRadius=int(params["max_radius"]),
        )
        if detected is None:
            raise OMRProcessingError("No OMR bubbles were detected in the configured region")
        return [Bubble(float(x + offset_x), float(y + offset_y), float(r)) for x, y, r in detected[0]]

    def _circles_to_grid(self, circles: Sequence[Bubble], x_clusters: int, y_clusters: int) -> Tuple[List[List[Bubble]], int]:
        expected = x_clusters * y_clusters
        if len(circles) < int(expected * 0.90):
            raise OMRProcessingError(f"Only {len(circles)} of approximately {expected} expected bubbles were detected")

        x_centers, x_labels = self._kmeans_1d([bubble.x for bubble in circles], x_clusters)
        y_centers, y_labels = self._kmeans_1d([bubble.y for bubble in circles], y_clusters)
        slots: Dict[Tuple[int, int], Tuple[float, Bubble]] = {}
        for bubble, x_label, y_label in zip(circles, x_labels, y_labels):
            distance = (bubble.x - x_centers[x_label]) ** 2 + (bubble.y - y_centers[y_label]) ** 2
            key = (int(x_label), int(y_label))
            if key not in slots or distance < slots[key][0]:
                slots[key] = (distance, bubble)

        radii = [bubble.radius for bubble in circles]
        fallback_radius = float(np.median(radii))
        grid: List[List[Bubble]] = []
        for x_index in range(x_clusters):
            column: List[Bubble] = []
            for y_index in range(y_clusters):
                item = slots.get((x_index, y_index))
                if item is None:
                    # The printed layout is regular, so use the cluster intersection as a conservative fallback.
                    column.append(Bubble(float(x_centers[x_index]), float(y_centers[y_index]), fallback_radius))
                else:
                    column.append(item[1])
            grid.append(column)
        return grid, len(slots)

    @staticmethod
    def _kmeans_1d(values: Sequence[float], clusters: int) -> Tuple[np.ndarray, np.ndarray]:
        data = np.float32(values).reshape(-1, 1)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.01)
        _, labels, centers = cv2.kmeans(data, clusters, None, criteria, 20, cv2.KMEANS_PP_CENTERS)
        raw_centers = centers.ravel()
        order = np.argsort(raw_centers)
        mapping = np.empty(clusters, dtype=np.int32)
        mapping[order] = np.arange(clusters, dtype=np.int32)
        sorted_centers = raw_centers[order]
        sorted_labels = mapping[labels.ravel()]
        return sorted_centers, sorted_labels

    def _bubble_features(self, image: np.ndarray, bubble: Bubble) -> Dict[str, Any]:
        ratio = float(self.config["classification"]["inner_radius_ratio"])
        radius = max(4, int(round(bubble.radius * ratio)))
        cx, cy = int(round(bubble.x)), int(round(bubble.y))
        y1, y2 = max(0, cy - radius), min(image.shape[0], cy + radius + 1)
        x1, x2 = max(0, cx - radius), min(image.shape[1], cx + radius + 1)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return {
                "score": 0.0,
                "dark_score": 0.0,
                "blue_score": 0.0,
                "blue_ratio": 0.0,
                "ink_type": "unknown",
            }

        yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
        local_cx = cx - x1
        local_cy = cy - y1
        mask = (xx - local_cx) ** 2 + (yy - local_cy) ** 2 <= radius ** 2
        if not np.any(mask):
            return {
                "score": 0.0,
                "dark_score": 0.0,
                "blue_score": 0.0,
                "blue_ratio": 0.0,
                "ink_type": "unknown",
            }

        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray_values = gray_crop[mask]
        # Pencil, black pen, and printed dark ink are represented by grayscale darkness.
        # The inner-circle crop excludes most of the printed bubble border.
        dark_score = float(1.0 - np.mean(gray_values) / 255.0)

        blue_cfg = self.config["classification"].get("blue_ink", {})
        blue_enabled = bool(blue_cfg.get("enabled", True))
        blue_ratio = 0.0
        blue_score = 0.0
        if blue_enabled:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hue = hsv[:, :, 0]
            saturation = hsv[:, :, 1]
            value = hsv[:, :, 2]
            b, g, r = cv2.split(crop)
            hue_min = int(blue_cfg.get("hue_min", 85))
            hue_max = int(blue_cfg.get("hue_max", 145))
            min_saturation = int(blue_cfg.get("min_saturation", 35))
            min_value = int(blue_cfg.get("min_value", 20))
            min_dominance = int(blue_cfg.get("min_blue_dominance", 8))
            blue_pixels = (
                (hue >= hue_min)
                & (hue <= hue_max)
                & (saturation >= min_saturation)
                & (value >= min_value)
                & (b.astype(np.int16) - r.astype(np.int16) >= min_dominance)
            )
            inner_blue = blue_pixels[mask]
            blue_ratio = float(np.mean(inner_blue)) if inner_blue.size else 0.0
            if np.any(inner_blue):
                saturation_strength = float(np.mean(saturation[mask][inner_blue]) / 255.0)
            else:
                saturation_strength = 0.0
            gain = float(blue_cfg.get("score_gain", 1.30))
            saturation_weight = float(blue_cfg.get("saturation_weight", 0.12))
            blue_score = float(min(1.0, gain * blue_ratio + saturation_weight * saturation_strength))

        combined_score = float(max(dark_score, blue_score))
        blue_ink_ratio = float(blue_cfg.get("ink_ratio_threshold", 0.08)) if blue_enabled else 1.0
        ink_type = "blue" if blue_ratio >= blue_ink_ratio else "dark"
        return {
            "score": round(combined_score, 6),
            "dark_score": round(dark_score, 6),
            "blue_score": round(blue_score, 6),
            "blue_ratio": round(blue_ratio, 6),
            "ink_type": ink_type,
        }

    def _bubble_score(self, image: np.ndarray, bubble: Bubble) -> float:
        return float(self._bubble_features(image, bubble)["score"])

    def _classify_scores(self, scores: Sequence[float], labels: Sequence[str], threshold: float) -> Dict[str, Any]:
        cfg = self.config["classification"]
        margin_threshold = float(cfg["minimum_margin"])
        secondary_threshold = max(
            threshold + float(cfg.get("multiple_secondary_margin", 0.04)),
            threshold * float(cfg.get("multiple_secondary_factor", 1.12)),
        )
        multiple_relative_ratio = float(cfg.get("multiple_relative_ratio", 0.72))

        order = np.argsort(np.asarray(scores))[::-1]
        best_index = int(order[0])
        second_index = int(order[1])
        best_score = float(scores[best_index])
        second_score = float(scores[second_index])
        margin = best_score - second_score
        second_ratio = second_score / max(best_score, 1e-6)

        if best_score < threshold:
            status = "blank"
            selected = None
            marked_indices: List[int] = []
            confidence = max(0.0, min(1.0, (threshold - best_score) / max(threshold, 1e-6)))
        elif second_score >= secondary_threshold and second_ratio >= multiple_relative_ratio:
            status = "multiple"
            selected = None
            marked_indices = [
                index for index, score in enumerate(scores)
                if score >= secondary_threshold and score / max(best_score, 1e-6) >= multiple_relative_ratio
            ]
            if best_index not in marked_indices:
                marked_indices.insert(0, best_index)
            confidence = min(1.0, 0.55 + 0.45 * second_ratio)
        elif margin < margin_threshold:
            status = "uncertain"
            selected = None
            marked_indices = [best_index, second_index]
            confidence = max(0.0, min(1.0, margin / margin_threshold))
        else:
            status = "single"
            selected = labels[best_index]
            marked_indices = [best_index]
            mark_strength = max(0.0, min(1.0, (best_score - threshold) / 0.30))
            separation = max(0.0, min(1.0, margin / 0.30))
            confidence = 0.55 + 0.25 * mark_strength + 0.20 * separation

        return {
            "selected": selected,
            "status": status,
            "confidence": round(float(max(0.0, min(1.0, confidence))), 4),
            "best_label": labels[best_index],
            "best_score": round(best_score, 4),
            "second_best_label": labels[second_index],
            "second_best_score": round(second_score, 4),
            "score_separation": round(margin, 4),
            "second_to_best_ratio": round(second_ratio, 4),
            "marked_labels": [labels[index] for index in marked_indices],
            "scores": {labels[index]: round(float(score), 4) for index, score in enumerate(scores)},
        }

    def _read_answers(self, image: np.ndarray, grid: Sequence[Sequence[Bubble]]) -> List[Dict[str, Any]]:
        labels = list(self.config["answer_grid"]["options"])
        threshold = float(self.config["classification"]["answer_mark_threshold"])
        answers: List[Dict[str, Any]] = []
        for group in range(4):
            for row in range(25):
                bubbles = [grid[group * 5 + option][row] for option in range(5)]
                features = [self._bubble_features(image, bubble) for bubble in bubbles]
                scores = [float(item["score"]) for item in features]
                for bubble, score in zip(bubbles, scores):
                    bubble.score = score
                classified = self._classify_scores(scores, labels, threshold)
                best_index = labels.index(classified["best_label"])
                classified["question"] = group * 25 + row + 1
                classified["ink_type"] = features[best_index]["ink_type"] if classified["status"] == "single" else None
                classified["marked_ink_types"] = {
                    label: features[index]["ink_type"]
                    for index, label in enumerate(labels)
                    if label in classified["marked_labels"]
                }
                classified["dark_scores"] = {
                    labels[index]: round(float(item["dark_score"]), 4)
                    for index, item in enumerate(features)
                }
                classified["blue_scores"] = {
                    labels[index]: round(float(item["blue_score"]), 4)
                    for index, item in enumerate(features)
                }
                classified["blue_ratios"] = {
                    labels[index]: round(float(item["blue_ratio"]), 4)
                    for index, item in enumerate(features)
                }
                classified["bubble_centers"] = {
                    labels[index]: [round(bubble.x, 2), round(bubble.y, 2)]
                    for index, bubble in enumerate(bubbles)
                }
                answers.append(classified)
        return answers

    def _read_digit_columns(self, image: np.ndarray, columns: Sequence[Sequence[Bubble]], field_name: str) -> Dict[str, Any]:
        labels = [str(value) for value in range(10)]
        threshold = float(self.config["classification"]["identity_mark_threshold"])
        digit_results: List[Dict[str, Any]] = []
        display: List[str] = []
        confidences: List[float] = []
        for column_index, column in enumerate(columns, start=1):
            features = [self._bubble_features(image, bubble) for bubble in column]
            scores = [float(item["score"]) for item in features]
            for bubble, score in zip(column, scores):
                bubble.score = score
            classified = self._classify_scores(scores, labels, threshold)
            digit = classified["selected"] if classified["status"] == "single" else None
            digit_status = "valid" if digit is not None else classified["status"]
            best_index = labels.index(classified["best_label"])
            digit_results.append({
                "column": column_index,
                "selected": digit,
                "status": digit_status,
                "confidence": classified["confidence"],
                "best_digit": classified["best_label"],
                "best_score": classified["best_score"],
                "score_separation": classified["score_separation"],
                "marked_digits": classified["marked_labels"],
                "ink_type": features[best_index]["ink_type"] if digit is not None else None,
                "scores": classified["scores"],
                "dark_scores": {
                    labels[index]: round(float(item["dark_score"]), 4)
                    for index, item in enumerate(features)
                },
                "blue_scores": {
                    labels[index]: round(float(item["blue_score"]), 4)
                    for index, item in enumerate(features)
                },
                "blue_ratios": {
                    labels[index]: round(float(item["blue_ratio"]), 4)
                    for index, item in enumerate(features)
                },
            })
            display.append(digit if digit is not None else "?")
            confidences.append(float(classified["confidence"]))

        valid = all(item["status"] == "valid" for item in digit_results)
        return {
            "field": field_name,
            "value": "".join(display) if valid else None,
            "display_value": "".join(display),
            "status": "valid" if valid else "invalid",
            "confidence": round(float(np.mean(confidences)), 4),
            "digits": digit_results,
        }

    def _draw_corner_detection(self, image: np.ndarray, marks: Mapping[str, MarkDetection]) -> np.ndarray:
        output = image.copy()
        colors = {
            "top_left": (0, 180, 0),
            "top_right": (255, 120, 0),
            "bottom_right": (0, 0, 255),
            "bottom_left": (180, 0, 180),
        }
        points = []
        for name in CORNER_ORDER:
            mark = marks[name]
            color = (0, 165, 255) if mark.inferred else colors[name]
            x, y, w, h = mark.bbox
            thickness = 2 if mark.inferred else 3
            cv2.rectangle(output, (x - 5, y - 5), (x + w + 5, y + h + 5), color, thickness)
            center = (int(round(mark.center[0])), int(round(mark.center[1])))
            points.append(center)
            marker_type = cv2.MARKER_TILTED_CROSS if mark.inferred else cv2.MARKER_CROSS
            cv2.drawMarker(output, center, color, marker_type, 24, thickness)
            source_label = "INFERRED" if mark.inferred else "DETECTED"
            cv2.putText(
                output,
                f"{name} {source_label} {mark.confidence:.2f}",
                (max(5, x - 10), max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.polylines(output, [np.asarray(points, dtype=np.int32)], True, (0, 165, 255), 3, cv2.LINE_AA)
        return output

    def _draw_aligned_targets(self, aligned: np.ndarray) -> np.ndarray:
        output = aligned.copy()
        targets = self.config["registration_targets"]
        points = []
        for name in CORNER_ORDER:
            x, y = [int(round(v)) for v in targets[name]]
            points.append((x, y))
            cv2.circle(output, (x, y), 16, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.drawMarker(output, (x, y), (0, 180, 0), cv2.MARKER_CROSS, 26, 2)
            tx = max(5, min(self.aligned_width - 170, x + 12))
            ty = max(24, min(self.aligned_height - 10, y + 24))
            cv2.putText(output, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.polylines(output, [np.asarray(points, dtype=np.int32)], True, (0, 165, 255), 3, cv2.LINE_AA)
        center = (self.aligned_width // 2, self.aligned_height // 2)
        cv2.drawMarker(output, center, (180, 0, 180), cv2.MARKER_CROSS, 32, 2)
        cv2.putText(
            output,
            "ROTATED + PERSPECTIVE-CORRECTED + CENTERED",
            (max(10, center[0] - 250), 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 0, 180),
            2,
            cv2.LINE_AA,
        )
        return output

    @staticmethod
    def _resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
        scale = height / image.shape[0]
        width = int(round(image.shape[1] * scale))
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    def _make_alignment_debug(self, original_debug: np.ndarray, aligned_debug: np.ndarray) -> np.ndarray:
        target_height = 900
        left = self._resize_to_height(original_debug, target_height)
        right = self._resize_to_height(aligned_debug, target_height)
        header_height = 48
        canvas = np.full((target_height + header_height, left.shape[1] + right.shape[1], 3), 255, np.uint8)
        canvas[header_height:, :left.shape[1]] = left
        canvas[header_height:, left.shape[1]:] = right
        cv2.putText(canvas, "Detected registration marks", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Rotated, corrected, and centered page", (left.shape[1] + 18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 20), 2, cv2.LINE_AA)
        return canvas

    def _draw_omr_overlay(
        self,
        aligned: np.ndarray,
        answer_grid: Sequence[Sequence[Bubble]],
        answers: Sequence[Mapping[str, Any]],
        identity_grid: Sequence[Sequence[Bubble]],
        candidate_number: Mapping[str, Any],
        exam_code: Mapping[str, Any],
    ) -> np.ndarray:
        output = aligned.copy()
        status_colors = {
            "blank": (255, 160, 0),
            "multiple": (0, 0, 255),
            "uncertain": (0, 180, 255),
        }
        options = list(self.config["answer_grid"]["options"])

        for item in answers:
            question = int(item["question"])
            group = (question - 1) // 25
            row = (question - 1) % 25
            status = str(item["status"])
            selected = item["selected"]
            if status == "single":
                color = (255, 70, 20) if item.get("ink_type") == "blue" else (0, 180, 0)
            else:
                color = status_colors[status]
            for option_index, option in enumerate(options):
                bubble = answer_grid[group * 5 + option_index][row]
                center = (int(round(bubble.x)), int(round(bubble.y)))
                radius = int(round(bubble.radius + 3))
                if selected == option:
                    cv2.circle(output, center, radius, color, 3, cv2.LINE_AA)
                    cv2.circle(output, center, 4, color, -1, cv2.LINE_AA)
                elif status in {"multiple", "uncertain"} and option in item["marked_labels"]:
                    cv2.circle(output, center, radius, color, 3, cv2.LINE_AA)
            if status != "single":
                first = answer_grid[group * 5][row]
                cv2.putText(
                    output,
                    status.upper(),
                    (int(first.x - 20), int(first.y - 13)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        self._draw_digit_overlay(output, identity_grid[:4], candidate_number, "Candidate")
        self._draw_digit_overlay(output, identity_grid[4:], exam_code, "Exam")

        header_height = 52
        canvas = np.full((output.shape[0] + header_height, output.shape[1], 3), 255, dtype=np.uint8)
        canvas[header_height:, :] = output
        header = (
            f"Candidate: {candidate_number.get('display_value', '?')}   "
            f"Exam: {exam_code.get('display_value', '?')}   |   "
            "Green=dark/pencil   Blue=blue pen   Red=multiple   Orange=review"
        )
        cv2.putText(
            canvas,
            header,
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        return canvas

    @staticmethod
    def _draw_digit_overlay(output: np.ndarray, columns: Sequence[Sequence[Bubble]], field: Mapping[str, Any], label: str) -> None:
        for column, digit_result in zip(columns, field["digits"]):
            digit = digit_result["selected"]
            if digit is not None:
                bubble = column[int(digit)]
                color = (255, 70, 20) if digit_result.get("ink_type") == "blue" else (0, 180, 0)
                cv2.circle(
                    output,
                    (int(round(bubble.x)), int(round(bubble.y))),
                    int(round(bubble.radius + 4)),
                    color,
                    3,
                    cv2.LINE_AA,
                )
            else:
                color = (0, 0, 255)
                for marked in digit_result["marked_digits"]:
                    bubble = column[int(marked)]
                    cv2.circle(
                        output,
                        (int(round(bubble.x)), int(round(bubble.y))),
                        int(round(bubble.radius + 4)),
                        color,
                        3,
                        cv2.LINE_AA,
                    )

    @staticmethod
    def _write_json(path: Path, data: Mapping[str, Any]) -> None:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _page_csv_row(self, result: Mapping[str, Any]) -> Dict[str, Any]:
        alignment = result.get("alignment") or {}
        correction = alignment.get("correction") or {}
        summary = result.get("summary") or {}
        processing = result.get("processing") or {}
        row: Dict[str, Any] = {
            "document_id": result.get("document_id"),
            "source_file": result.get("source_file"),
            "overall_status": result.get("overall_status"),
            "candidate_number": (result.get("candidate_number") or {}).get("value"),
            "candidate_number_display": (result.get("candidate_number") or {}).get("display_value"),
            "exam_code": (result.get("exam_code") or {}).get("value"),
            "exam_code_display": (result.get("exam_code") or {}).get("display_value"),
            "alignment_confidence": alignment.get("confidence"),
            "detected_corner_count": alignment.get("detected_corner_count"),
            "inferred_corner_count": alignment.get("inferred_corner_count"),
            "inferred_corners": ",".join(alignment.get("inferred_corners") or []),
            "mark_score_threshold": alignment.get("mark_score_threshold"),
            "source_rotation_degrees": correction.get("source_rotation_degrees"),
            "applied_rotation_degrees": correction.get("applied_rotation_degrees"),
            "elapsed_seconds": processing.get("elapsed_seconds"),
            "single_answer_count": summary.get("single_answer_count", 0),
            "blank_count": summary.get("blank_count", 0),
            "multiple_mark_count": summary.get("multiple_mark_count", 0),
            "uncertain_count": summary.get("uncertain_count", 0),
            "dark_mark_count": summary.get("dark_mark_count", 0),
            "blue_mark_count": summary.get("blue_mark_count", 0),
            "error": result.get("error", ""),
        }
        answers = result.get("answers") or {}
        for question in range(1, 101):
            answer = answers.get(str(question), {})
            selected = answer.get("selected")
            status = answer.get("status")
            if selected is not None:
                row[f"Q{question}"] = selected
            elif status:
                row[f"Q{question}"] = f"[{str(status).upper()}]"
            else:
                row[f"Q{question}"] = ""
        return row

    def _write_page_csv(self, path: Path, result: Mapping[str, Any]) -> None:
        row = self._page_csv_row(result)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)

    def _write_batch_outputs(self, output_dir: Path, results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        rows = [self._page_csv_row(result) for result in results]
        all_csv = output_dir / "all_results.csv"
        if rows:
            with all_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        status_counts: Dict[str, int] = {}
        for result in results:
            status = str(result.get("overall_status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1

        summary_results = []
        for result in results:
            processing = result.get("processing") or {}
            summary = result.get("summary") or {}
            alignment = result.get("alignment") or {}
            correction = alignment.get("correction") or {}
            summary_results.append({
                "document_id": result.get("document_id"),
                "source_file": result.get("source_file"),
                "status": result.get("overall_status"),
                "candidate_number": (result.get("candidate_number") or {}).get("display_value"),
                "exam_code": (result.get("exam_code") or {}).get("display_value"),
                "alignment_confidence": alignment.get("confidence"),
                "detected_corner_count": alignment.get("detected_corner_count", 0),
                "inferred_corner_count": alignment.get("inferred_corner_count", 0),
                "inferred_corners": ",".join(alignment.get("inferred_corners") or []),
                "mark_score_threshold": alignment.get("mark_score_threshold"),
                "source_rotation_degrees": correction.get("source_rotation_degrees"),
                "applied_rotation_degrees": correction.get("applied_rotation_degrees"),
                "elapsed_seconds": processing.get("elapsed_seconds"),
                "single_answer_count": summary.get("single_answer_count", 0),
                "blank_count": summary.get("blank_count", 0),
                "multiple_mark_count": summary.get("multiple_mark_count", 0),
                "uncertain_count": summary.get("uncertain_count", 0),
                "dark_mark_count": summary.get("dark_mark_count", 0),
                "blue_mark_count": summary.get("blue_mark_count", 0),
                "error": result.get("error", ""),
            })

        aggregate = {
            "template_id": self.config.get("template_id"),
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "total_images": len(results),
            "status_counts": status_counts,
            "accepted": status_counts.get("accepted", 0),
            "needs_review": status_counts.get("needs_review", 0),
            "rejected": status_counts.get("rejected", 0),
            "pages_using_corner_inference": int(
                sum(1 for item in summary_results if int(item.get("inferred_corner_count") or 0) > 0)
            ),
            "total_inferred_corners": int(
                sum(int(item.get("inferred_corner_count") or 0) for item in summary_results)
            ),
            "total_dark_answer_marks": int(sum(item["dark_mark_count"] for item in summary_results)),
            "total_blue_answer_marks": int(sum(item["blue_mark_count"] for item in summary_results)),
            "results": summary_results,
            "artifacts": {
                "all_results_csv": str(all_csv),
                "summary_json": str(output_dir / "process_summary.json"),
                "summary_csv": str(output_dir / "process_summary.csv"),
                "summary_markdown": str(output_dir / "process_summary.md"),
            },
        }
        self._write_json(output_dir / "process_summary.json", aggregate)

        summary_csv = output_dir / "process_summary.csv"
        if summary_results:
            with summary_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(summary_results[0].keys()))
                writer.writeheader()
                writer.writerows(summary_results)

        markdown_lines = [
            "# OMR Batch Processing Summary",
            "",
            f"- Template: `{aggregate['template_id']}`",
            f"- Total images: **{aggregate['total_images']}**",
            f"- Accepted: **{aggregate['accepted']}**",
            f"- Needs review: **{aggregate['needs_review']}**",
            f"- Rejected: **{aggregate['rejected']}**",
            f"- Pages using inferred corners: **{aggregate['pages_using_corner_inference']}**",
            f"- Total inferred corners: **{aggregate['total_inferred_corners']}**",
            f"- Dark/pencil answer marks: **{aggregate['total_dark_answer_marks']}**",
            f"- Blue-pen answer marks: **{aggregate['total_blue_answer_marks']}**",
            "",
            "| Document | Candidate | Exam | Status | Real corners | Inferred corners | Answers | Blank | Multiple | Uncertain | Dark | Blue | Rotation corrected | Time (s) |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for item in summary_results:
            rotation = item["applied_rotation_degrees"]
            rotation_text = "" if rotation is None else f"{rotation:.3f}°"
            elapsed = item["elapsed_seconds"]
            elapsed_text = "" if elapsed is None else f"{elapsed:.3f}"
            markdown_lines.append(
                f"| {item['document_id']} | {item['candidate_number'] or ''} | {item['exam_code'] or ''} | "
                f"{item['status']} | {item['detected_corner_count']} | {item['inferred_corner_count']} | "
                f"{item['single_answer_count']} | {item['blank_count']} | "
                f"{item['multiple_mark_count']} | {item['uncertain_count']} | {item['dark_mark_count']} | "
                f"{item['blue_mark_count']} | {rotation_text} | {elapsed_text} |"
            )
        (output_dir / "process_summary.md").write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
        return aggregate

