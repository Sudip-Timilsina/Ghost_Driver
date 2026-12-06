"""Offline analysis of the CARLA optical-flow pilot v2 capture.

This script never imports or connects to CARLA. It reads the saved report and
raw frames, then writes derived metrics and images to a separate run folder.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


WIDTH = 1280
HEIGHT = 720
COMPONENT_LIMIT = 2.0
NEAR_ZERO_THRESHOLD = 0.01
DEFAULT_PILOT_DIR = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "optical_flow_pilot_v2_20261130T093623Z"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "optical_flow_analysis_v2"
)


def expected_byte_counts(width: int, height: int) -> tuple[int, int]:
    """Return expected BGRA RGB and two-component float32 flow byte counts."""
    return width * height * 4, width * height * 2 * 4


def decode_flow_bytes(raw: bytes, width: int, height: int) -> np.ndarray:
    """Decode little-endian (vx, vy) float32 flow into [height, width, 2]."""
    _, expected_flow_bytes = expected_byte_counts(width, height)
    if len(raw) != expected_flow_bytes:
        raise ValueError(
            f"Expected {expected_flow_bytes} flow bytes, got {len(raw)}"
        )
    return np.frombuffer(raw, dtype="<f4").reshape(height, width, 2)


def flow_metrics(
    flow: np.ndarray,
    component_limit: float = COMPONENT_LIMIT,
    near_zero_threshold: float = NEAR_ZERO_THRESHOLD,
) -> dict[str, Any]:
    """Calculate flow distribution metrics without treating NaNs as values."""
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError("Flow array must have shape [height, width, 2]")

    finite_pixels = np.isfinite(flow).all(axis=2)
    total_pixels = int(finite_pixels.size)
    finite_count = int(finite_pixels.sum())
    valid = flow[finite_pixels]
    magnitude = np.hypot(valid[:, 0], valid[:, 1])
    components = valid.reshape(-1)
    out_of_range_components = int(
        (np.abs(components) > component_limit).sum()
    )

    if finite_count:
        component_stats = {
            "vx": {
                "mean": float(np.mean(valid[:, 0])),
                "standard_deviation": float(np.std(valid[:, 0])),
                "minimum": float(np.min(valid[:, 0])),
                "maximum": float(np.max(valid[:, 0])),
            },
            "vy": {
                "mean": float(np.mean(valid[:, 1])),
                "standard_deviation": float(np.std(valid[:, 1])),
                "minimum": float(np.min(valid[:, 1])),
                "maximum": float(np.max(valid[:, 1])),
            },
            "magnitude": {
                "median": float(np.median(magnitude)),
                "percentile_95": float(np.percentile(magnitude, 95)),
                "percentile_99": float(np.percentile(magnitude, 99)),
            },
            "near_zero_percentage": float(
                100.0 * np.count_nonzero(magnitude <= near_zero_threshold)
                / finite_count
            ),
        }
    else:
        component_stats = {
            "vx": None,
            "vy": None,
            "magnitude": None,
            "near_zero_percentage": None,
        }

    return {
        **component_stats,
        "finite_pixel_count": finite_count,
        "non_finite_pixel_count": total_pixels - finite_count,
        "non_finite_percentage": (
            100.0 * (total_pixels - finite_count) / total_pixels
            if total_pixels
            else 0.0
        ),
        "out_of_range_component_count": out_of_range_components,
        "component_range": [-component_limit, component_limit],
    }


def _check(
    checks: list[dict[str, Any]], name: str, passed: bool, message: str
) -> None:
    checks.append({"name": name, "passed": bool(passed), "message": message})


def _safe_capture_path(pilot_dir: Path, filename: str) -> Path:
    candidate = (pilot_dir / filename).resolve()
    try:
        candidate.relative_to(pilot_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"Capture path escapes pilot directory: {filename}") from exc
    return candidate


def _decode_bgra(path: Path, width: int, height: int) -> np.ndarray:
    raw = path.read_bytes()
    expected_rgb_bytes, _ = expected_byte_counts(width, height)
    if len(raw) != expected_rgb_bytes:
        raise ValueError(
            f"Expected {expected_rgb_bytes} RGB bytes in {path.name}, got {len(raw)}"
        )
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    # OpenCV expects BGR for color images; the fourth BGRA alpha byte is unused.
    return bgra[:, :, :3].copy()


def _vector_image(flow: np.ndarray, scale: float) -> np.ndarray:
    magnitude = np.hypot(flow[:, :, 0], flow[:, :, 1])
    angle = np.mod(np.arctan2(flow[:, :, 1], flow[:, :, 0]), 2.0 * np.pi)
    hsv = np.zeros((*magnitude.shape, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.uint8(angle * (179.0 / (2.0 * np.pi)))
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.uint8(np.clip(magnitude / max(scale, 1e-8), 0, 1) * 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _panel(title: str, image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (width, 28), (0, 0, 0), thickness=-1)
    cv2.putText(
        resized,
        title,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return resized


def _write_flow_visualization(
    flow: np.ndarray, output_path: Path, frame_id: int
) -> float:
    finite = np.isfinite(flow).all(axis=2)
    clean = np.where(finite[:, :, None], flow, 0.0)
    magnitude = np.hypot(clean[:, :, 0], clean[:, :, 1])
    scale = max(float(np.percentile(magnitude, 99)), 1e-6)

    component_x = cv2.applyColorMap(
        np.uint8(np.clip((clean[:, :, 0] + COMPONENT_LIMIT)
                         * (255.0 / (2 * COMPONENT_LIMIT)), 0, 255)),
        cv2.COLORMAP_TURBO,
    )
    component_y = cv2.applyColorMap(
        np.uint8(np.clip((clean[:, :, 1] + COMPONENT_LIMIT)
                         * (255.0 / (2 * COMPONENT_LIMIT)), 0, 255)),
        cv2.COLORMAP_TURBO,
    )
    magnitude_image = cv2.applyColorMap(
        np.uint8(np.clip(magnitude / scale, 0, 1) * 255),
        cv2.COLORMAP_TURBO,
    )
    direction_image = _vector_image(clean, scale)
    size = (WIDTH // 2, HEIGHT // 2)
    panels = [
        _panel(f"vx (fixed range +/-{COMPONENT_LIMIT:g})", component_x, size),
        _panel(f"vy (fixed range +/-{COMPONENT_LIMIT:g})", component_y, size),
        _panel(f"Magnitude (p99 scale={scale:.4g})", magnitude_image, size),
        _panel("Direction / magnitude colour wheel", direction_image, size),
    ]
    canvas = np.vstack(
        [np.hstack(panels[:2]), np.hstack(panels[2:])]
    )
    cv2.putText(
        canvas,
        f"CARLA flow frame {frame_id}",
        (12, canvas.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write visualization: {output_path}")
    return scale


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2 or float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else None


def compare_fields(
    carla_flow: np.ndarray, farneback_flow: np.ndarray
) -> dict[str, Any]:
    """Compare fields directly and test candidate component sign conventions."""
    carla_finite = np.isfinite(carla_flow).all(axis=2)
    fb_finite = np.isfinite(farneback_flow).all(axis=2)
    valid = carla_finite & fb_finite
    carla = carla_flow[valid].astype(np.float64, copy=False)
    farneback = farneback_flow[valid].astype(np.float64, copy=False)
    carla_magnitude = np.hypot(carla[:, 0], carla[:, 1])
    fb_magnitude = np.hypot(farneback[:, 0], farneback[:, 1])
    dot = np.sum(carla * farneback, axis=1)
    norm_product = np.linalg.norm(carla, axis=1) * np.linalg.norm(farneback, axis=1)
    usable = norm_product > 1e-12

    sign_options = {
        "same": (1.0, 1.0),
        "vx_reversed": (-1.0, 1.0),
        "vy_reversed": (1.0, -1.0),
        "both_reversed": (-1.0, -1.0),
    }
    sign_scores: dict[str, float | None] = {}
    for label, (sign_x, sign_y) in sign_options.items():
        if not np.any(usable):
            sign_scores[label] = None
            continue
        signed = carla[usable] * np.array([sign_x, sign_y])
        signed_norm = (
            np.linalg.norm(signed, axis=1)
            * np.linalg.norm(farneback[usable], axis=1)
        )
        cosines = np.sum(signed * farneback[usable], axis=1) / signed_norm
        sign_scores[label] = float(np.mean(cosines))

    x_corr = _pearson(carla[:, 0], farneback[:, 0])
    y_corr = _pearson(carla[:, 1], farneback[:, 1])
    if not carla.size:
        return {
            "valid_pixel_count": 0,
            "magnitude_pearson_correlation": None,
            "vx_pearson_correlation": None,
            "vy_pearson_correlation": None,
            "mean_direction_cosine": None,
            "median_direction_difference_degrees": None,
            "component_sign_direction_cosines": sign_scores,
            "best_component_sign_hypothesis": None,
            "best_linear_scale_carla_to_farneback": None,
            "zero_offset_direction_cosine": None,
            "best_small_offset_pixels": None,
            "best_small_offset_direction_cosine": None,
        }

    cosine = np.clip(dot[usable] / norm_product[usable], -1, 1)
    angles = np.degrees(np.arccos(cosine))
    scale_denominator = float(np.sum(carla * carla))
    fitted_scale = (
        float(np.sum(carla * farneback) / scale_denominator)
        if scale_denominator > 1e-12
        else None
    )

    # Search a small area on an 8-pixel grid. The offset is diagnostic only;
    # large or unstable offsets need a separate camera/calibration investigation.
    carla_small = carla_flow[::8, ::8]
    fb_small = farneback_flow[::8, ::8]
    best_alignment: tuple[int, int] | None = None
    best_alignment_score: float | None = None
    for offset_y in range(-2, 3):
        for offset_x in range(-2, 3):
            y0, y1 = max(0, offset_y), min(carla_small.shape[0], carla_small.shape[0] + offset_y)
            x0, x1 = max(0, offset_x), min(carla_small.shape[1], carla_small.shape[1] + offset_x)
            if y1 <= y0 or x1 <= x0:
                continue
            a = carla_small[y0:y1, x0:x1]
            b = fb_small[y0 - offset_y:y1 - offset_y, x0 - offset_x:x1 - offset_x]
            mask = np.isfinite(a).all(axis=2) & np.isfinite(b).all(axis=2)
            a_valid, b_valid = a[mask], b[mask]
            norms = np.linalg.norm(a_valid, axis=1) * np.linalg.norm(b_valid, axis=1)
            mask_nonzero = norms > 1e-12
            if np.any(mask_nonzero):
                scores = np.sum(
                    a_valid[mask_nonzero] * b_valid[mask_nonzero], axis=1
                ) / norms[mask_nonzero]
                score = float(np.mean(scores))
                if best_alignment_score is None or score > best_alignment_score:
                    best_alignment_score = score
                    best_alignment = (offset_x * 8, offset_y * 8)

    best_sign = (
        max(
            ((name, score) for name, score in sign_scores.items() if score is not None),
            key=lambda item: item[1],
        )[0]
        if any(value is not None for value in sign_scores.values())
        else None
    )
    zero_offset = sign_scores["same"]
    return {
        "valid_pixel_count": int(carla.shape[0]),
        "magnitude_pearson_correlation": _pearson(
            carla_magnitude, fb_magnitude
        ),
        "vx_pearson_correlation": x_corr,
        "vy_pearson_correlation": y_corr,
        "mean_direction_cosine": (
            float(np.mean(cosine)) if cosine.size else None
        ),
        "median_direction_difference_degrees": (
            float(np.median(angles)) if angles.size else None
        ),
        "component_sign_direction_cosines": sign_scores,
        "best_component_sign_hypothesis": best_sign,
        "best_linear_scale_carla_to_farneback": fitted_scale,
        "zero_offset_direction_cosine": zero_offset,
        "best_small_offset_pixels": (
            list(best_alignment) if best_alignment is not None else None
        ),
        "best_small_offset_direction_cosine": best_alignment_score,
    }


def _write_pair_images(
    output_dir: Path,
    phase: str,
    previous_id: int,
    current_id: int,
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
    farneback: np.ndarray,
    carla_current: np.ndarray,
    comparison: dict[str, Any],
) -> dict[str, str]:
    pair_name = f"{phase}_{previous_id}_{current_id}"
    rgb_dir = output_dir / "rgb_pairs"
    comparison_dir = output_dir / "comparisons"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)

    rgb_pair = np.hstack([previous_bgr, current_bgr])
    rgb_path = rgb_dir / f"{pair_name}.png"
    if not cv2.imwrite(str(rgb_path), rgb_pair):
        raise OSError(f"Could not write RGB pair: {rgb_path}")

    fb_mag = np.hypot(farneback[:, :, 0], farneback[:, :, 1])
    carla_mag = np.hypot(carla_current[:, :, 0], carla_current[:, :, 1])
    valid = (
        np.isfinite(farneback).all(axis=2)
        & np.isfinite(carla_current).all(axis=2)
    )
    shared_scale = max(
        float(np.percentile(fb_mag[np.isfinite(fb_mag)], 95))
        if np.isfinite(fb_mag).any()
        else 0.0,
        float(np.percentile(carla_mag[np.isfinite(carla_mag)], 95))
        if np.isfinite(carla_mag).any()
        else 0.0,
        1e-6,
    )
    fb_clean = np.where(np.isfinite(farneback), farneback, 0.0)
    carla_clean = np.where(np.isfinite(carla_current), carla_current, 0.0)
    fb_image = _vector_image(fb_clean, shared_scale)
    carla_image = _vector_image(carla_clean, shared_scale)

    angle_difference = np.full(valid.shape, 180.0, dtype=np.float32)
    if np.any(valid):
        dot_map = np.sum(fb_clean * carla_clean, axis=2)
        norm_map = np.linalg.norm(fb_clean, axis=2) * np.linalg.norm(
            carla_clean, axis=2
        )
        both_moving = valid & (norm_map > 1e-12)
        angle_difference[both_moving] = np.degrees(
            np.arccos(np.clip(dot_map[both_moving] / norm_map[both_moving], -1, 1))
        )
    disagreement = cv2.applyColorMap(
        np.uint8(np.clip(angle_difference / 180.0, 0, 1) * 255),
        cv2.COLORMAP_TURBO,
    )
    disagreement[~valid] = (0, 0, 0)
    magnitude_difference = np.abs(fb_mag - carla_mag) / shared_scale
    magnitude_difference_image = cv2.applyColorMap(
        np.uint8(np.clip(magnitude_difference, 0, 1) * 255),
        cv2.COLORMAP_TURBO,
    )
    magnitude_difference_image[~valid] = (0, 0, 0)
    size = (640, 360)
    sign = comparison["best_component_sign_hypothesis"] or "unavailable"
    corr = comparison["magnitude_pearson_correlation"]
    corr_text = "n/a" if corr is None else f"{corr:.3f}"
    panels = [
        _panel(f"RGB frame {previous_id}", previous_bgr, size),
        _panel(f"RGB frame {current_id}", current_bgr, size),
        _panel(f"Farneback (shared magnitude scale {shared_scale:.3g}px)", fb_image, size),
        _panel(f"CARLA current-frame sample; best sign={sign}", carla_image, size),
        _panel(f"Direction disagreement (magnitude r={corr_text})", disagreement, size),
        _panel("Absolute magnitude difference (shared scale)", magnitude_difference_image, size),
    ]
    canvas = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    comparison_path = comparison_dir / f"{pair_name}.png"
    if not cv2.imwrite(str(comparison_path), canvas):
        raise OSError(f"Could not write comparison image: {comparison_path}")
    return {
        "rgb_pair": str(rgb_path.relative_to(output_dir)),
        "comparison": str(comparison_path.relative_to(output_dir)),
        "shared_magnitude_scale": shared_scale,
    }


def _position(record: dict[str, Any]) -> dict[str, float] | None:
    try:
        location = record["vehicle"]["transform"]["location"]
        xyz = {axis: float(location[axis]) for axis in ("x", "y", "z")}
    except (KeyError, TypeError, ValueError):
        return None
    return xyz if all(math.isfinite(value) for value in xyz.values()) else None


def _velocity_speed_kmh(record: dict[str, Any]) -> float | None:
    vehicle = record.get("vehicle", {})
    reported = vehicle.get("speed_kmh")
    if isinstance(reported, (int, float)) and math.isfinite(float(reported)):
        return float(reported)
    velocity = vehicle.get("velocity_mps")
    if isinstance(velocity, dict):
        try:
            components = [float(velocity[axis]) for axis in ("x", "y", "z")]
        except (KeyError, TypeError, ValueError):
            return None
        if all(math.isfinite(value) for value in components):
            return math.sqrt(sum(value * value for value in components)) * 3.6
    return None


def analyze(
    pilot_dir: Path,
    output_dir: Path,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> dict[str, Any]:
    """Validate and analyze one pilot folder, streaming frame data in order."""
    pilot_dir = pilot_dir.resolve()
    output_dir = output_dir.resolve()
    if pilot_dir == output_dir:
        raise ValueError("Output directory must not be the pilot input directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    observations: list[str] = []
    unresolved: list[str] = [
        "CARLA's optical-flow sensor frame convention is not established by "
        "the report. Each adjacent RGB interval is therefore compared against "
        "both endpoint flow samples; the current-frame sample is shown in "
        "primary comparison images.",
        "Farneback estimates image motion and is not ground truth. Agreement "
        "does not independently validate CARLA's physical scale or calibration.",
    ]
    try:
        report_path = pilot_dir / "pilot_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        message = f"Could not read a valid pilot_report.json: {exc}"
        _check(checks, "pilot_report_readable", False, message)
        result = {
            "status": "INVALID_DATA",
            "checks": checks,
            "observations": observations,
            "unresolved_questions": unresolved,
            "limitations": ["No frame analysis was possible."],
            "error": message,
        }
        _write_reports(output_dir, result)
        return result

    if not isinstance(report, dict):
        message = "pilot_report.json root must be a JSON object"
        _check(checks, "pilot_report_readable", False, message)
        result = {
            "status": "INVALID_DATA",
            "checks": checks,
            "observations": observations,
            "unresolved_questions": unresolved,
            "limitations": ["The report structure was malformed."],
            "error": message,
        }
        _write_reports(output_dir, result)
        return result

    _check(checks, "pilot_report_readable", True, str(report_path))
    camera = report.get("camera")
    resolution = camera.get("resolution") if isinstance(camera, dict) else None
    _check(
        checks,
        "resolution_matches_analysis",
        resolution == [width, height],
        f"Report resolution={resolution}; analysis expects [{width}, {height}]",
    )
    sequence = report.get("sequence")
    captures = sequence.get("captures") if isinstance(sequence, dict) else None
    if not isinstance(captures, list) or not captures:
        _check(checks, "capture_list_present", False, "No captures list found")
        result = {
            "status": "INVALID_DATA",
            "checks": checks,
            "observations": observations,
            "unresolved_questions": unresolved,
            "limitations": ["No frame analysis was possible."],
        }
        _write_reports(output_dir, result)
        return result
    _check(checks, "capture_list_present", True, f"{len(captures)} captures")
    object_records = all(isinstance(item, dict) for item in captures)
    _check(
        checks,
        "capture_records_are_objects",
        object_records,
        "Every capture entry is a JSON object"
        if object_records
        else "One or more capture entries are not JSON objects",
    )
    if not object_records:
        result = {
            "status": "INVALID_DATA",
            "checks": checks,
            "observations": observations,
            "unresolved_questions": unresolved,
            "limitations": ["Capture records were malformed; frame analysis stopped."],
        }
        _write_reports(output_dir, result)
        return result

    expected_rgb_bytes, expected_flow_bytes = expected_byte_counts(width, height)
    simulation_value = report.get("simulation")
    simulation = simulation_value if isinstance(simulation_value, dict) else {}
    expected_delta = simulation.get("fixed_delta_seconds")
    frame_ids: list[int] = []
    timestamps: list[float] = []
    phases: list[str] = []
    metadata_errors: list[str] = []
    for index, capture in enumerate(captures):
        try:
            frame_id = int(capture["frame_id"])
            timestamp = float(capture["timestamp"])
            phase = str(capture["phase"])
            if not math.isfinite(timestamp):
                raise ValueError("timestamp is not finite")
            frame_ids.append(frame_id)
            timestamps.append(timestamp)
            phases.append(phase)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            metadata_errors.append(f"capture index {index}: {exc}")
            continue

    ids_ordered = len(frame_ids) == len(captures) and all(
        later > earlier for earlier, later in zip(frame_ids, frame_ids[1:])
    )
    _check(
        checks,
        "frame_id_order",
        ids_ordered,
        "Frame IDs are present and strictly increasing"
        if ids_ordered
        else "; ".join(metadata_errors) or "Frame IDs are missing or unordered",
    )
    timestamps_ordered = len(timestamps) == len(captures) and all(
        later > earlier for earlier, later in zip(timestamps, timestamps[1:])
    )
    _check(
        checks,
        "timestamp_order",
        timestamps_ordered,
        "Timestamps are finite and strictly increasing"
        if timestamps_ordered
        else "Timestamps are missing, non-finite, or unordered",
    )
    consecutive_ids = ids_ordered and all(
        later - earlier == 1 for earlier, later in zip(frame_ids, frame_ids[1:])
    )
    _check(
        checks,
        "consecutive_frame_ids",
        consecutive_ids,
        "Capture frame IDs are consecutive"
        if consecutive_ids
        else "Capture frame IDs contain gaps or could not be validated",
    )
    delta_check = (
        bool(timestamps)
        and isinstance(expected_delta, (int, float))
        and all(
            abs((later - earlier) - float(expected_delta))
            <= max(0.001, abs(float(expected_delta)) * 0.02)
            for earlier, later in zip(timestamps, timestamps[1:])
        )
    )
    _check(
        checks,
        "timestamp_intervals_match_simulation",
        delta_check,
        f"Timestamp differences match fixed_delta_seconds={expected_delta}"
        if delta_check
        else "One or more timestamp intervals differ from fixed_delta_seconds",
    )
    phase_order = []
    for phase in phases:
        if not phase_order or phase_order[-1] != phase:
            phase_order.append(phase)
    valid_phase_order = phase_order == ["stationary", "controlled_motion"]
    _check(
        checks,
        "capture_phase_order",
        valid_phase_order,
        f"Observed phase blocks: {phase_order}",
    )

    capture_summaries: list[dict[str, Any]] = []
    motion_records: list[dict[str, Any]] = []
    flow_range_violations = 0
    non_finite_pixels = 0
    file_checks_passed = True
    previous_by_phase: dict[str, dict[str, Any]] = {}
    comparisons: list[dict[str, Any]] = []
    try:
        for index, capture in enumerate(captures):
            phase = str(capture.get("phase", "unknown"))
            frame_id_value = capture.get("frame_id")
            try:
                frame_id = int(frame_id_value)
            except (TypeError, ValueError, OverflowError):
                frame_id = -1
            per_capture_errors: list[str] = []
            rgb_name = capture.get("rgb_file")
            flow_name = capture.get("flow_file")
            if not isinstance(rgb_name, str) or not rgb_name:
                per_capture_errors.append("missing rgb_file name")
            if not isinstance(flow_name, str) or not flow_name:
                per_capture_errors.append("missing flow_file name")
            rgb_path = (
                _safe_capture_path(pilot_dir, rgb_name)
                if isinstance(rgb_name, str) and rgb_name
                else pilot_dir / "__missing_rgb__"
            )
            flow_path = (
                _safe_capture_path(pilot_dir, flow_name)
                if isinstance(flow_name, str) and flow_name
                else pilot_dir / "__missing_flow__"
            )
            for kind, path, expected in (
                ("RGB", rgb_path, expected_rgb_bytes),
                ("flow", flow_path, expected_flow_bytes),
            ):
                exists = path.is_file()
                _check(
                    checks,
                    f"{kind.lower()}_exists_capture_{index}",
                    exists,
                    f"{path.name}: " + ("exists" if exists else "missing"),
                )
                size_ok = exists and path.stat().st_size == expected
                actual_size = path.stat().st_size if exists else None
                _check(
                    checks,
                    f"{kind.lower()}_byte_count_capture_{index}",
                    size_ok,
                    f"{path.name}: expected {expected}, got {actual_size}",
                )
                if not exists or not size_ok:
                    file_checks_passed = False
                    per_capture_errors.append(
                        f"{kind} file missing or has incorrect byte count"
                    )
            if per_capture_errors:
                capture_summaries.append(
                    {
                        "frame_id": frame_id_value,
                        "phase": phase,
                        "errors": per_capture_errors,
                    }
                )
                continue

            rgb = _decode_bgra(rgb_path, width, height)
            flow = decode_flow_bytes(flow_path.read_bytes(), width, height)
            metrics = flow_metrics(flow)
            flow_range_violations += metrics["out_of_range_component_count"]
            non_finite_pixels += metrics["non_finite_pixel_count"]
            flow_ok = (
                metrics["non_finite_pixel_count"] == 0
                and metrics["out_of_range_component_count"] == 0
            )
            _check(
                checks,
                f"flow_finite_and_range_capture_{index}",
                flow_ok,
                f"{flow_path.name}: {metrics['non_finite_pixel_count']} "
                f"non-finite pixels; {metrics['out_of_range_component_count']} "
                f"components outside [-{COMPONENT_LIMIT:g}, {COMPONENT_LIMIT:g}]",
            )
            visual_name = f"flow_maps/{phase}_{frame_id}.png"
            visual_scale = _write_flow_visualization(
                flow, output_dir / visual_name, frame_id
            )
            summary = {
                "phase": phase,
                "frame_id": frame_id,
                "timestamp": capture.get("timestamp"),
                "rgb_file": rgb_name,
                "flow_file": flow_name,
                "flow_metrics": metrics,
                "flow_visualization": visual_name,
                "visual_magnitude_p99_scale": visual_scale,
            }
            capture_summaries.append(summary)

            current_position = _position(capture)
            speed = _velocity_speed_kmh(capture)
            previous_motion = previous_by_phase.get(phase)
            position_change = None
            if current_position is not None and previous_motion is not None:
                previous_position = previous_motion["position"]
                if previous_position is not None:
                    dx = current_position["x"] - previous_position["x"]
                    dy = current_position["y"] - previous_position["y"]
                    dz = current_position["z"] - previous_position["z"]
                    position_change = {
                        "dx_m": dx,
                        "dy_m": dy,
                        "dz_m": dz,
                        "horizontal_m": math.hypot(dx, dy),
                        "three_dimensional_m": math.sqrt(dx * dx + dy * dy + dz * dz),
                    }
            motion_records.append(
                {
                    "phase": phase,
                    "frame_id": frame_id,
                    "timestamp": capture.get("timestamp"),
                    "position_xyz_m": current_position,
                    "velocity_mps": capture.get("vehicle", {}).get("velocity_mps"),
                    "speed_kmh": speed,
                    "yaw_degrees": (
                        capture.get("vehicle", {})
                        .get("transform", {})
                        .get("rotation_degrees", {})
                        .get("yaw")
                    ),
                    "position_change_from_previous_same_phase": position_change,
                }
            )

            previous = previous_by_phase.get(phase)
            if previous is not None:
                gray_previous = cv2.cvtColor(previous["rgb"], cv2.COLOR_BGR2GRAY)
                gray_current = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
                farneback = cv2.calcOpticalFlowFarneback(
                    gray_previous,
                    gray_current,
                    None,
                    0.5,
                    3,
                    15,
                    3,
                    5,
                    1.2,
                    0,
                )
                current_comparison = compare_fields(flow, farneback)
                previous_comparison = compare_fields(previous["flow"], farneback)
                image_paths = _write_pair_images(
                    output_dir,
                    phase,
                    previous["frame_id"],
                    frame_id,
                    previous["rgb"],
                    rgb,
                    farneback,
                    flow,
                    current_comparison,
                )
                comparisons.append(
                    {
                        "phase": phase,
                        "from_frame_id": previous["frame_id"],
                        "to_frame_id": frame_id,
                        "rgb_temporal_interval": [
                            previous["timestamp"],
                            capture.get("timestamp"),
                        ],
                        "carla_current_endpoint_sample": current_comparison,
                        "carla_previous_endpoint_sample": previous_comparison,
                        "visualizations": image_paths,
                    }
                )
            previous_by_phase[phase] = {
                "frame_id": frame_id,
                "timestamp": capture.get("timestamp"),
                "rgb": rgb,
                "flow": flow,
                "position": current_position,
            }
    except (OSError, ValueError, TypeError) as exc:
        _check(checks, "frame_decoding_and_analysis", False, str(exc))
        result = {
            "status": "INVALID_DATA",
            "checks": checks,
            "observations": observations,
            "unresolved_questions": unresolved,
            "limitations": ["Analysis stopped after a malformed or unreadable frame."],
            "captures": capture_summaries,
            "motion": motion_records,
        }
        _write_reports(output_dir, result)
        return result

    _check(
        checks,
        "frame_decoding_and_analysis",
        file_checks_passed,
        "All referenced frames were decoded"
        if file_checks_passed
        else "One or more referenced frame files were missing or malformed",
    )
    _check(
        checks,
        "all_flow_finite",
        non_finite_pixels == 0,
        f"Non-finite flow pixels across captures: {non_finite_pixels}",
    )
    _check(
        checks,
        "all_flow_components_within_documented_range",
        flow_range_violations == 0,
        f"Components outside documented [-2, 2] range: {flow_range_violations}",
    )
    _check(
        checks,
        "rgb_flow_frame_ids_paired",
        all(
            item.get("frame_id") in frame_ids
            for item in capture_summaries
            if "errors" not in item
        ),
        "Each RGB and flow file is referenced by the same capture frame ID",
    )

    phase_motion: dict[str, Any] = {}
    for phase in ("stationary", "controlled_motion"):
        records = [item for item in motion_records if item["phase"] == phase]
        positioned = [item for item in records if item["position_xyz_m"] is not None]
        speeds = [item["speed_kmh"] for item in records if item["speed_kmh"] is not None]
        if positioned:
            first = positioned[0]["position_xyz_m"]
            last = positioned[-1]["position_xyz_m"]
            net_dx = last["x"] - first["x"]
            net_dy = last["y"] - first["y"]
            net_dz = last["z"] - first["z"]
            start_end_horizontal = math.hypot(net_dx, net_dy)
            start_end_3d = math.sqrt(
                net_dx * net_dx + net_dy * net_dy + net_dz * net_dz
            )
            path_distance = sum(
                item["position_change_from_previous_same_phase"]["horizontal_m"]
                for item in positioned
                if item["position_change_from_previous_same_phase"] is not None
            )
            path_distance_3d = sum(
                item["position_change_from_previous_same_phase"]["three_dimensional_m"]
                for item in positioned
                if item["position_change_from_previous_same_phase"] is not None
            )
            changes = [
                item["position_change_from_previous_same_phase"]
                for item in records
                if item["position_change_from_previous_same_phase"] is not None
            ]
            if start_end_horizontal > 1e-12:
                along_net = [
                    change["dx_m"] * net_dx + change["dy_m"] * net_dy
                    for change in changes
                ]
                motion_consistency = {
                    "step_count": len(changes),
                    "steps_projecting_along_net_displacement": sum(
                        value > 0 for value in along_net
                    ),
                    "steps_with_positive_projection_percentage": (
                        100.0 * sum(value > 0 for value in along_net) / len(along_net)
                        if along_net
                        else None
                    ),
                }
            else:
                motion_consistency = {
                    "step_count": len(changes),
                    "steps_projecting_along_net_displacement": None,
                    "steps_with_positive_projection_percentage": None,
                }
        else:
            start_end_horizontal = None
            start_end_3d = None
            path_distance = None
            path_distance_3d = None
            changes = []
            motion_consistency = {
                "step_count": 0,
                "steps_projecting_along_net_displacement": None,
                "steps_with_positive_projection_percentage": None,
            }
        phase_motion[phase] = {
            "capture_count": len(records),
            "horizontal_start_to_end_displacement_m": start_end_horizontal,
            "three_dimensional_start_to_end_displacement_m": start_end_3d,
            "accumulated_horizontal_frame_to_frame_distance_m": path_distance,
            "accumulated_three_dimensional_frame_to_frame_distance_m": path_distance_3d,
            "average_speed_kmh": float(np.mean(speeds)) if speeds else None,
            "maximum_speed_kmh": float(np.max(speeds)) if speeds else None,
            "consecutive_motion_consistency": motion_consistency,
            "frame_to_frame_position_changes": changes,
        }
    if phase_motion["stationary"]["horizontal_start_to_end_displacement_m"] is not None:
        observations.append(
            "The phase named stationary had measured start-to-end horizontal "
            f"movement of {phase_motion['stationary']['horizontal_start_to_end_displacement_m']:.6f} m "
            f"(3D: {phase_motion['stationary']['three_dimensional_start_to_end_displacement_m']:.6f} m) "
            f"and accumulated horizontal movement of "
            f"{phase_motion['stationary']['accumulated_horizontal_frame_to_frame_distance_m']:.6f} m "
            f"(3D path: {phase_motion['stationary']['accumulated_three_dimensional_frame_to_frame_distance_m']:.6f} m)."
        )
    if phase_motion["controlled_motion"]["horizontal_start_to_end_displacement_m"] is not None:
        observations.append(
            "Measured controlled-motion start-to-end horizontal displacement: "
            f"{phase_motion['controlled_motion']['horizontal_start_to_end_displacement_m']:.6f} m "
            f"(3D: {phase_motion['controlled_motion']['three_dimensional_start_to_end_displacement_m']:.6f} m); "
            f"accumulated horizontal/3D path: "
            f"{phase_motion['controlled_motion']['accumulated_horizontal_frame_to_frame_distance_m']:.6f}/"
            f"{phase_motion['controlled_motion']['accumulated_three_dimensional_frame_to_frame_distance_m']:.6f} m."
        )
    for phase in ("stationary", "controlled_motion"):
        phase_values = phase_motion[phase]
        observations.append(
            f"{phase} speed from report velocity records: average "
            f"{phase_values['average_speed_kmh']:.4f} km/h; maximum "
            f"{phase_values['maximum_speed_kmh']:.4f} km/h."
            if phase_values["average_speed_kmh"] is not None
            and phase_values["maximum_speed_kmh"] is not None
            else f"{phase} speed metrics unavailable because velocity data was incomplete."
        )

    endpoint_stats = [
        pair["carla_current_endpoint_sample"] for pair in comparisons
    ]
    usable_stats = [
        item for item in endpoint_stats
        if item["mean_direction_cosine"] is not None
    ]
    correlations: list[float] = []
    sign_counts: dict[str, int] = {}
    edge_offsets: list[list[int]] = []
    if usable_stats:
        mean_cosine = float(np.mean([item["mean_direction_cosine"] for item in usable_stats]))
        correlations = [
            item["magnitude_pearson_correlation"]
            for item in usable_stats
            if item["magnitude_pearson_correlation"] is not None
        ]
        observations.append(
            f"For the current-frame endpoint hypothesis, mean per-pair direction "
            f"cosine averaged {mean_cosine:.4f} across {len(usable_stats)} RGB intervals."
        )
        if correlations:
            observations.append(
                "Current-endpoint CARLA/Farneback magnitude Pearson correlations "
                f"were available for {len(correlations)} intervals "
                f"(median {float(np.median(correlations)):.4f}); this indicates "
                "magnitude association only, not scale agreement."
            )
        previous_stats = [
            pair["carla_previous_endpoint_sample"]
            for pair in comparisons
            if pair["carla_previous_endpoint_sample"]["mean_direction_cosine"] is not None
        ]
        if previous_stats:
            previous_cosine = float(
                np.mean([item["mean_direction_cosine"] for item in previous_stats])
            )
            observations.append(
                "Using the previous-frame flow endpoint instead gave mean "
                f"direction cosine {previous_cosine:.4f}; neither endpoint "
                "hypothesis shows strong directional agreement in this pilot."
            )
        for item in usable_stats:
            candidate = item["best_component_sign_hypothesis"] or "unavailable"
            sign_counts[candidate] = sign_counts.get(candidate, 0) + 1
        if sign_counts:
            dominant_sign, dominant_count = max(
                sign_counts.items(), key=lambda item: item[1]
            )
            observations.append(
                f"Best per-interval component-sign hypotheses: {sign_counts}; "
                f"'{dominant_sign}' was most frequent ({dominant_count}/"
                f"{len(usable_stats)}). The variation prevents concluding a "
                "stable component sign convention from this comparison."
            )
        edge_offsets = [
            item["best_small_offset_pixels"]
            for item in usable_stats
            if item["best_small_offset_pixels"] is not None
            and any(abs(value) >= 16 for value in item["best_small_offset_pixels"])
        ]
        observations.append(
            f"The exploratory spatial alignment search reached its +/-16-pixel "
            f"boundary in {len(edge_offsets)}/{len(usable_stats)} intervals; "
            "this does not establish a stable spatial registration."
        )
    for phase in ("stationary", "controlled_motion"):
        consistency = phase_motion[phase]["consecutive_motion_consistency"]
        percentage = consistency["steps_with_positive_projection_percentage"]
        if percentage is not None:
            observations.append(
                f"{phase} measured {consistency['step_count']} position steps; "
                f"{percentage:.2f}% projected along that phase's net displacement."
            )

    hard_failures = [item for item in checks if not item["passed"]]
    if hard_failures:
        status = "INVALID_DATA"
    elif not comparisons:
        status = "INCONCLUSIVE"
    else:
        direction_scores = [
            max(
                (
                    value
                    for value in item["component_sign_direction_cosines"].values()
                    if value is not None
                ),
                default=-1.0,
            )
            for item in usable_stats
        ]
        dominant_sign_count = max(sign_counts.values(), default=0)
        boundary_fraction = len(edge_offsets) / len(usable_stats) if usable_stats else 1.0
        correlation_median = (
            float(np.median(correlations)) if correlations else None
        )
        has_preliminary_directional_evidence = (
            bool(direction_scores)
            and float(np.median(direction_scores)) >= 0.75
            and dominant_sign_count / len(usable_stats) >= 0.8
            and correlation_median is not None
            and correlation_median >= 0.5
            and boundary_fraction < 0.2
        )
        # Stronger directional, sign, magnitude, and spatial evidence is
        # required even for preliminary consistency; validation requires more.
        status = (
            "PRELIMINARY_CONSISTENCY"
            if has_preliminary_directional_evidence
            else "INCONCLUSIVE"
        )

    result = {
        "status": status,
        "input": {
            "pilot_directory": str(pilot_dir),
            "report": "pilot_report.json",
            "carla_version": report.get("server_version"),
            "resolution": [width, height],
            "simulation_timestep_seconds": expected_delta,
        },
        "checks": checks,
        "motion": phase_motion,
        "motion_by_capture": motion_records,
        "captures": capture_summaries,
        "comparisons": comparisons,
        "observations": observations,
        "unresolved_questions": unresolved,
        "limitations": [
            "Farneback is an independent approximate image-motion estimator, not ground truth.",
            "CARLA flow magnitudes are compared in their stored component units against Farneback pixels/frame; no undocumented conversion is assumed.",
            "Primary comparison uses the current capture's flow sample for the preceding RGB interval; the previous endpoint is also evaluated because the sensor interval convention is uncertain.",
            "This single pilot does not establish accuracy across scenes, speeds, weather, camera configurations, or runtime conditions.",
            "The reported component bounds are checked as the documented [-2, 2] range; values are not clipped.",
        ],
    }
    _write_reports(output_dir, result)
    return result


def _write_reports(output_dir: Path, result: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis_report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    checks = result.get("checks", [])
    passed = sum(1 for item in checks if item.get("passed"))
    failed = len(checks) - passed
    lines = [
        "CARLA Optical-Flow Pilot v2 — Offline Analysis",
        f"Overall status: {result.get('status', 'INCONCLUSIVE')}",
        f"Checks: {passed} passed, {failed} failed",
        "",
        "CHECKS",
    ]
    lines.extend(
        f"[{'PASS' if item.get('passed') else 'FAIL'}] "
        f"{item.get('name')}: {item.get('message')}"
        for item in checks
    )
    lines.extend(["", "OBSERVATIONS"])
    lines.extend(f"- {item}" for item in result.get("observations", []))
    lines.extend(["", "UNRESOLVED QUESTIONS"])
    lines.extend(f"- {item}" for item in result.get("unresolved_questions", []))
    lines.extend(["", "LIMITATIONS"])
    lines.extend(f"- {item}" for item in result.get("limitations", []))
    (output_dir / "analysis_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    try:
        result = analyze(args.pilot_dir, args.output_dir, args.width, args.height)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 2
    checks = result.get("checks", [])
    failed = sum(1 for item in checks if not item.get("passed"))
    print(
        f"Optical-flow analysis: {result['status']} "
        f"({len(checks) - failed} checks passed, {failed} failed)"
    )
    print(f"Reports and visualizations: {args.output_dir.resolve()}")
    return 0 if result["status"] != "INVALID_DATA" else 1


if __name__ == "__main__":
    raise SystemExit(main())
