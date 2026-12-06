"""Controlled CARLA optical-flow temporal-convention diagnostic.

Importing this module is offline and has no CARLA side effects. Run it
explicitly to connect to CARLA and collect a separate diagnostic dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray


WIDTH = 1280
HEIGHT = 720
FOV_DEGREES = 90.0
TIME_STEPS_SECONDS = (0.05, 0.1)
REQUIRED_CARLA_VERSION = "0.9.16"
REQUIRED_MAP = "Town10HD_Opt"
VEHICLE_BLUEPRINT = "vehicle.tesla.model3"
TARGET_BLUEPRINT = "static.prop.advertisement"
RGB_BLUEPRINT = "sensor.camera.rgb"
FLOW_BLUEPRINT = "sensor.camera.optical_flow"
CAMERA_MOUNT = {"x": 1.5, "y": 0.0, "z": 1.4}
FLOW_COMPONENT_LIMIT = 2.0
SENSOR_TICK_EVERY_SIMULATION_STEP = 0.0
MAX_CALLBACK_FLUSH_TICKS = 2
MAX_CALLBACK_FLUSH_WAIT_SECONDS = 1.0
MAX_CALLBACK_FINALIZE_WAIT_SECONDS = 1.0
CALLBACK_FINALIZATION_QUIET_SECONDS = 0.05
DEFAULT_MAX_PENDING_CALLBACK_EVENTS = 8
DEFAULT_RUN_ROOT = Path(__file__).resolve().parents[2] / "runs" / "optical_flow_temporal_convention"

FlowArray = NDArray[np.float32]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DiagnosticConfig:
    """Controls shared by both fixed-timestep configurations."""

    host: str = "127.0.0.1"
    port: int = 2000
    connection_timeout_seconds: float = 10.0
    sensor_timeout_seconds: float = 15.0
    max_pending_callback_events: int = DEFAULT_MAX_PENDING_CALLBACK_EVENTS
    output_dir: Path | None = None
    preflight_only: bool = False
    width: int = WIDTH
    height: int = HEIGHT
    fov_degrees: float = FOV_DEGREES
    target_blueprint: str = TARGET_BLUEPRINT
    target_distance_m: float = 20.0
    target_speed_mps: float = 2.0
    target_interior_margin_px: int = 8
    still_duration_seconds: float = 0.2
    motion_duration_seconds: float = 0.4
    principal_point_convention: str = "image_dimension_midpoint"
    timestamp_tolerance_seconds: float = 1e-5
    minimum_landmarks: int = 8
    preflight_still_frames: int = 3
    preflight_move_steps: int = 2
    minimum_target_bbox_area_fraction: float = 0.005
    minimum_preflight_landmarks: int = 20
    minimum_landmark_tracking_success_ratio: float = 0.6
    minimum_rgb_direction_cosine: float = 0.8
    rgb_displacement_relative_tolerance: float = 0.35
    rgb_displacement_absolute_tolerance_px: float = 1.0
    minimum_steady_motion_samples: int = 4
    classification_relative_error_tolerance: float = 0.2


class DiagnosticError(RuntimeError):
    """Raised when a diagnostic run cannot be trusted or completed."""


@dataclass(frozen=True)
class SensorMeasurementEvent:
    """Small callback record; pixel payloads remain in the raw archive."""

    sensor_name: str
    frame_id: int | None
    measurement_timestamp: float | None
    callback_sequence: int
    callback_monotonic: float
    callback_timestamp_utc: str
    transform: Mapping[str, Any] | None
    transform_matrix: list[list[float]] | None
    width: int | None
    height: int | None
    fov: float | None
    raw_relative_path: str | None
    raw_write_error: str | None
    metadata_error: str | None

    @property
    def frame(self) -> int | None:
        return self.frame_id

    @property
    def timestamp(self) -> float | None:
        return self.measurement_timestamp


class SensorCallbackRecorder:
    """Archive callbacks, bound queued metadata, and finalize integrity checks."""

    def __init__(
        self,
        config_dir: Path,
        max_pending_callback_events: int = DEFAULT_MAX_PENDING_CALLBACK_EVENTS,
    ) -> None:
        self.config_dir = config_dir
        self.log_path = config_dir / "sync_diagnostics.jsonl"
        self.queues: dict[str, queue.Queue[SensorMeasurementEvent]] = {
            "rgb": queue.Queue(maxsize=max_pending_callback_events),
            "flow": queue.Queue(maxsize=max_pending_callback_events),
        }
        self.max_pending_callback_events = max_pending_callback_events
        self.sensors: dict[str, Any] = {}
        self._condition = threading.Condition()
        self._lock = self._condition
        self._callback_sequences = {"rgb": 0, "flow": 0}
        self._seen_frame_ids: dict[str, set[int]] = {"rgb": set(), "flow": set()}
        self.expected_frame_ids: set[int] = set()
        self._last_arrival_frame: dict[str, int | None] = {"rgb": None, "flow": None}
        self.latest_received: dict[str, dict[str, Any] | None] = {
            "rgb": None,
            "flow": None,
        }
        self.duplicate_frame_ids: dict[str, set[int]] = {"rgb": set(), "flow": set()}
        self.queue_high_water_marks = {"rgb": 0, "flow": 0}
        self.overflow_counts = {"rgb": 0, "flow": 0}
        self.out_of_order_callbacks: list[dict[str, Any]] = []
        self.callback_errors: list[str] = []
        self.finalization_errors: list[str] = []
        self._active_callbacks = 0
        self._finalizing = False
        self._closed = False
        self._late_during_finalization = 0
        self._late_after_close = 0
        self._late_after_close_at_finalize = 0
        self._final_summary: dict[str, Any] | None = None
        self.stopped_sensor_ids: set[int] = set()
        self.tick_count = 0
        self.latest_world_frame: int | None = None
        self.latest_world_timestamp: float | None = None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def listen(self, sensor_name: str, sensor: Any) -> None:
        self.sensors[sensor_name] = sensor
        sensor.listen(lambda measurement: self.receive(sensor_name, measurement))

    def _append_log(self, record: Mapping[str, Any]) -> None:
        try:
            with self._condition:
                with self.log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
        except (OSError, TypeError, ValueError) as exc:
            message = (
                f"Could not append synchronization log: {type(exc).__name__}: {exc}"
            )
            with self._condition:
                target = self.finalization_errors if self._closed else self.callback_errors
                target.append(message)
                self._condition.notify_all()

    def receive(self, sensor_name: str, measurement: Any) -> None:
        """Archive a callback without retaining its full CARLA measurement."""
        arrival_monotonic = time.monotonic()
        arrival_utc = datetime.now(timezone.utc).isoformat()
        with self._condition:
            late_after_close = self._closed
            if late_after_close:
                self._late_after_close += 1
            else:
                self._active_callbacks += 1
                if self._finalizing:
                    self._late_during_finalization += 1
            self._callback_sequences[sensor_name] += 1
            sequence = self._callback_sequences[sensor_name]
        try:
            self._record_received_callback(
                sensor_name,
                measurement,
                sequence,
                arrival_monotonic,
                arrival_utc,
                late_after_close,
            )
        except Exception as exc:
            message = (
                f"{sensor_name} callback {sequence} processing failed: "
                f"{type(exc).__name__}: {exc}"
            )
            with self._condition:
                target = (
                    self.finalization_errors
                    if late_after_close
                    else self.callback_errors
                )
                target.append(message)
                self._condition.notify_all()
            self._append_log(
                {
                    "event": "callback_processing_error",
                    "sensor": sensor_name,
                    "callback_sequence": sequence,
                    "late_after_close": late_after_close,
                    "error": message,
                }
            )
        finally:
            if not late_after_close:
                with self._condition:
                    self._active_callbacks -= 1
                    self._condition.notify_all()

    def _record_received_callback(
        self,
        sensor_name: str,
        measurement: Any,
        sequence: int,
        arrival_monotonic: float,
        arrival_utc: str,
        late_after_close: bool,
    ) -> None:
        try:
            frame_id: int | None = int(measurement.frame)
        except (AttributeError, TypeError, ValueError, OverflowError):
            frame_id = None
        try:
            measurement_timestamp = float(measurement.timestamp)
            if not math.isfinite(measurement_timestamp):
                measurement_timestamp = None
        except (AttributeError, TypeError, ValueError, OverflowError):
            measurement_timestamp = None

        with self._condition:
            duplicate = frame_id is not None and frame_id in self._seen_frame_ids[sensor_name]
            previous_frame = self._last_arrival_frame[sensor_name]
            out_of_order = (
                frame_id is not None
                and previous_frame is not None
                and frame_id < previous_frame
            )
            if not late_after_close and frame_id is not None:
                self._seen_frame_ids[sensor_name].add(frame_id)
                self._last_arrival_frame[sensor_name] = frame_id
                if duplicate:
                    self.duplicate_frame_ids[sensor_name].add(frame_id)
                if out_of_order:
                    self.out_of_order_callbacks.append(
                        {
                            "sensor": sensor_name,
                            "frame_id": frame_id,
                            "previous_arrival_frame_id": previous_frame,
                            "callback_sequence": sequence,
                        }
                    )
                self.latest_received[sensor_name] = {
                    "frame_id": frame_id,
                    "measurement_timestamp": measurement_timestamp,
                    "callback_timestamp_utc": arrival_utc,
                    "callback_monotonic": arrival_monotonic,
                    "callback_sequence": sequence,
                }

        extension = ".bgra" if sensor_name == "rgb" else ".f32"
        frame_label = "unknown" if frame_id is None else f"{frame_id:08d}"
        relative_path = (
            Path("callback_raw")
            / sensor_name
            / f"callback_{sequence:06d}_frame_{frame_label}{extension}"
        )
        raw_write_error: str | None = None
        try:
            raw_path = self.config_dir / relative_path
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(bytes(measurement.raw_data))
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raw_write_error = f"{type(exc).__name__}: {exc}"

        transform: Mapping[str, Any] | None = None
        transform_matrix: list[list[float]] | None = None
        metadata_error: str | None = None
        try:
            measurement_transform = measurement.transform
            transform = _transform_to_dict(measurement_transform)
            transform_matrix = _transform_matrix(measurement_transform).tolist()
        except (AttributeError, DiagnosticError, TypeError, ValueError) as exc:
            metadata_error = f"{type(exc).__name__}: {exc}"

        try:
            width = int(measurement.width)
            height = int(measurement.height)
            fov = float(measurement.fov)
        except (AttributeError, TypeError, ValueError, OverflowError):
            width = height = None
            fov = None
            metadata_error = metadata_error or "Malformed image dimensions or FOV"

        event = SensorMeasurementEvent(
            sensor_name=sensor_name,
            frame_id=frame_id,
            measurement_timestamp=measurement_timestamp,
            callback_sequence=sequence,
            callback_monotonic=arrival_monotonic,
            callback_timestamp_utc=arrival_utc,
            transform=transform,
            transform_matrix=transform_matrix,
            width=width,
            height=height,
            fov=fov,
            raw_relative_path=str(relative_path) if raw_write_error is None else None,
            raw_write_error=raw_write_error,
            metadata_error=metadata_error,
        )
        queue_overflow = False
        if not late_after_close and raw_write_error is None:
            try:
                self.queues[sensor_name].put_nowait(event)
            except queue.Full:
                queue_overflow = True
                with self._condition:
                    self.overflow_counts[sensor_name] += 1
                    self.callback_errors.append(
                        f"{sensor_name} callback queue overflow at frame {frame_id}"
                    )
            else:
                with self._condition:
                    self.queue_high_water_marks[sensor_name] = max(
                        self.queue_high_water_marks[sensor_name],
                        self.queues[sensor_name].qsize(),
                    )
        if raw_write_error is not None:
            with self._condition:
                target = (
                    self.finalization_errors
                    if late_after_close
                    else self.callback_errors
                )
                target.append(
                    f"{sensor_name} frame {frame_id}: raw archive failed: {raw_write_error}"
                )
        if metadata_error is not None and not late_after_close:
            with self._condition:
                self.callback_errors.append(
                    f"{sensor_name} frame {frame_id}: {metadata_error}"
                )

        record = {
            "event": "sensor_callback",
            "sensor": sensor_name,
            "frame_id": frame_id,
            "measurement_timestamp": measurement_timestamp,
            "callback_timestamp_utc": arrival_utc,
            "callback_monotonic": arrival_monotonic,
            "callback_sequence": sequence,
            "duplicate_frame_id": duplicate,
            "out_of_order": out_of_order,
            "previous_arrival_frame_id": previous_frame,
            "late_during_finalization": self._finalizing and not late_after_close,
            "late_after_close": late_after_close,
            "queue_lengths": self.queue_lengths(),
            "queue_high_water_marks": dict(self.queue_high_water_marks),
            "queue_overflow": queue_overflow,
            "overflow_counts": dict(self.overflow_counts),
            "raw_file": event.raw_relative_path,
            "raw_write_error": raw_write_error,
            "metadata_error": metadata_error,
        }
        self._append_log(record)

    def queue_lengths(self) -> dict[str, int]:
        return {name: sensor_queue.qsize() for name, sensor_queue in self.queues.items()}

    def sensor_alive(self) -> dict[str, bool | None]:
        alive: dict[str, bool | None] = {}
        for name, sensor in self.sensors.items():
            try:
                value = getattr(sensor, "is_alive")
                alive[name] = bool(value() if callable(value) else value)
            except (AttributeError, RuntimeError):
                alive[name] = None
        return alive

    def drain_into(
        self,
        pending: dict[str, dict[int, SensorMeasurementEvent]],
    ) -> int:
        drained = 0
        for name, sensor_queue in self.queues.items():
            while True:
                try:
                    event = sensor_queue.get_nowait()
                except queue.Empty:
                    break
                drained += 1
                self._store_event(name, event, pending)
        return drained

    def _store_event(
        self,
        sensor_name: str,
        event: SensorMeasurementEvent,
        pending: dict[str, dict[int, SensorMeasurementEvent]],
    ) -> None:
        if event.frame_id is None:
            self.callback_errors.append(
                f"{sensor_name} callback {event.callback_sequence} has an invalid frame ID"
            )
            return
        if event.raw_write_error is not None:
            return
        if event.metadata_error is not None:
            self.callback_errors.append(
                f"{sensor_name} frame {event.frame_id}: {event.metadata_error}"
            )
            return
        if event.frame_id in pending[sensor_name]:
            self.duplicate_frame_ids[sensor_name].add(event.frame_id)
            return
        pending[sensor_name][event.frame_id] = event

    def record_tick(
        self,
        world_frame: int,
        world_timestamp: float,
        phase: str,
        target_transform: Mapping[str, Any] | None,
        target_lateral_offset_m: float | None,
    ) -> None:
        with self._lock:
            self.tick_count += 1
            tick_number = self.tick_count
            self.latest_world_frame = world_frame
            self.latest_world_timestamp = world_timestamp
            latest_rgb = self.latest_received["rgb"]
            latest_flow = self.latest_received["flow"]
            callback_errors = list(self.callback_errors)
        self._append_log(
            {
                "event": "world_tick",
                "tick_number": tick_number,
                "returned_world_frame": world_frame,
                "world_timestamp": world_timestamp,
                "phase": phase,
                "target_transform": target_transform,
                "target_lateral_offset_command_m": target_lateral_offset_m,
                "latest_received_rgb": latest_rgb,
                "latest_received_optical_flow": latest_flow,
                "queue_lengths": self.queue_lengths(),
                "sensor_alive": self.sensor_alive(),
                "callback_errors": callback_errors,
            }
        )

    def write_summary(self, summary: Mapping[str, Any]) -> None:
        _atomic_json(self.config_dir / "sync_diagnostics.json", summary)

    def finalize(
        self,
        pending: dict[str, dict[int, SensorMeasurementEvent]],
    ) -> dict[str, Any]:
        """Stop sensors, drain in-flight callbacks for a bounded quiet window, and validate."""
        with self._condition:
            if self._closed:
                return self.assert_finalized_integrity()
            self._finalizing = True

        stop_errors: list[str] = []
        for sensor in self.sensors.values():
            try:
                sensor.stop()
            except Exception as exc:
                stop_errors.append(f"Sensor stop failed: {type(exc).__name__}: {exc}")
            else:
                self.stopped_sensor_ids.add(id(sensor))

        deadline = time.monotonic() + MAX_CALLBACK_FINALIZE_WAIT_SECONDS
        quiet_since: float | None = None
        active_at_close = 0
        while True:
            self.drain_into(pending)
            with self._condition:
                now = time.monotonic()
                queues_empty = all(
                    sensor_queue.empty() for sensor_queue in self.queues.values()
                )
                if self._active_callbacks == 0 and queues_empty:
                    if quiet_since is None:
                        quiet_since = now
                    if now - quiet_since >= CALLBACK_FINALIZATION_QUIET_SECONDS:
                        self._closed = True
                        break
                else:
                    quiet_since = None

                remaining = deadline - now
                if remaining <= 0.0:
                    active_at_close = self._active_callbacks
                    self._closed = True
                    self.finalization_errors.append(
                        "Timed out waiting for active callbacks or queued events to finish"
                    )
                    break
                self._condition.wait(
                    timeout=min(remaining, CALLBACK_FINALIZATION_QUIET_SECONDS / 2)
                )

        self.drain_into(pending)
        with self._condition:
            duplicate_expected = {
                name: sorted(self.duplicate_frame_ids[name] & self.expected_frame_ids)
                for name in ("rgb", "flow")
            }
            overflow_counts = dict(self.overflow_counts)
            callback_errors = list(self.callback_errors)
            late_during_finalization = self._late_during_finalization
            late_after_close = self._late_after_close
            self._late_after_close_at_finalize = late_after_close
            self.finalization_errors.extend(stop_errors)
            finalization_errors = list(self.finalization_errors)

        summary = {
            "event": "finalization",
            "status": "FAILED"
            if (
                any(duplicate_expected.values())
                or any(overflow_counts.values())
                or callback_errors
                or finalization_errors
                or active_at_close
            )
            else "FINALIZED",
            "expected_frame_ids": sorted(self.expected_frame_ids),
            "duplicate_expected_frame_ids": duplicate_expected,
            "overflow_counts": overflow_counts,
            "queue_high_water_marks": dict(self.queue_high_water_marks),
            "max_pending_callback_events_per_sensor": self.max_pending_callback_events,
            "callback_errors": callback_errors,
            "finalization_errors": finalization_errors,
            "late_during_finalization_count": late_during_finalization,
            "late_after_close_count_at_finalize": late_after_close,
            "active_callbacks_at_close": active_at_close,
            "queue_lengths_at_close": self.queue_lengths(),
            "pending_frame_ids_at_close": {
                name: sorted(pending[name])
                for name in ("rgb", "flow")
            },
            "sensor_alive_after_stop": self.sensor_alive(),
        }
        with self._condition:
            self._final_summary = summary
        self._append_log(summary)
        self.write_summary(summary)

        if summary["status"] != "FINALIZED":
            raise DiagnosticError(
                "Callback finalization failed: "
                + json.dumps(summary, allow_nan=False, sort_keys=True)
            )
        return summary

    def assert_finalized_integrity(self) -> dict[str, Any]:
        with self._condition:
            if not self._closed or self._final_summary is None:
                raise DiagnosticError("Callback recorder has not been finalized")
            late_after_close = self._late_after_close
            summary = dict(self._final_summary)
            finalization_errors = list(self.finalization_errors)
        integrity_errors = list(finalization_errors)
        if late_after_close > self._late_after_close_at_finalize:
            integrity_errors.append(
                f"{late_after_close - self._late_after_close_at_finalize} callback(s) "
                "arrived after recorder closure"
            )
        if integrity_errors:
            summary["status"] = "FAILED"
            summary["late_after_close_count_observed"] = late_after_close
            summary["finalization_errors"] = integrity_errors
            self._append_log(
                {
                    "event": "finalization_failure",
                    "reasons": integrity_errors,
                    "late_after_close_count": late_after_close,
                }
            )
            self.write_summary(summary)
            raise DiagnosticError(
                "Callback finalization failed: "
                + json.dumps(summary, allow_nan=False, sort_keys=True)
            )
        if summary["status"] != "FINALIZED":
            raise DiagnosticError(
                "Callback finalization failed: "
                + json.dumps(summary, allow_nan=False, sort_keys=True)
            )
        return summary


def _relative_callback_path(
    event: SensorMeasurementEvent,
    pair_directory: Path,
    config_directory: Path,
) -> str:
    if event.raw_relative_path is None:
        raise DiagnosticError(
            f"{event.sensor_name} callback {event.callback_sequence} has no archived raw file"
        )
    absolute_path = config_directory / event.raw_relative_path
    return str(Path("..") / absolute_path.relative_to(config_directory)) if (
        pair_directory != config_directory
    ) else event.raw_relative_path


def validate_config(config: DiagnosticConfig) -> None:
    """Validate all inputs before creating output or connecting to CARLA."""
    if not config.host.strip():
        raise ValueError("CARLA host must not be empty")
    if not 1 <= config.port <= 65535:
        raise ValueError("CARLA port must be in [1, 65535]")
    for label, value in (
        ("connection timeout", config.connection_timeout_seconds),
        ("sensor timeout", config.sensor_timeout_seconds),
        ("target distance", config.target_distance_m),
        ("target speed", config.target_speed_mps),
        ("still duration", config.still_duration_seconds),
        ("motion duration", config.motion_duration_seconds),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
    if config.width < 2 or config.height < 2:
        raise ValueError("Image dimensions must each be at least two pixels")
    if (
        not isinstance(config.max_pending_callback_events, int)
        or isinstance(config.max_pending_callback_events, bool)
        or config.max_pending_callback_events < 1
    ):
        raise ValueError("Maximum pending callback events must be a positive integer")
    if not math.isfinite(config.fov_degrees) or not 0.0 < config.fov_degrees < 180.0:
        raise ValueError("Horizontal FOV must be finite and in (0, 180) degrees")
    if not config.target_blueprint.strip():
        raise ValueError("Target blueprint ID must not be empty")
    if config.target_interior_margin_px < 0:
        raise ValueError("Target interior margin must be non-negative")
    if config.minimum_landmarks < 1:
        raise ValueError("Minimum landmark count must be positive")
    if config.preflight_still_frames < 2 or config.preflight_move_steps < 1:
        raise ValueError("Preflight needs at least two still frames and one move step")
    if config.minimum_preflight_landmarks < 1 or config.minimum_steady_motion_samples < 1:
        raise ValueError("Preflight landmarks and steady samples must be positive")
    if not 0.0 < config.minimum_target_bbox_area_fraction <= 1.0:
        raise ValueError("Minimum target bounding-box area fraction must be in (0, 1]")
    if not 0.0 < config.minimum_landmark_tracking_success_ratio <= 1.0:
        raise ValueError("Landmark tracking success ratio must be in (0, 1]")
    if not -1.0 <= config.minimum_rgb_direction_cosine <= 1.0:
        raise ValueError("Minimum RGB direction cosine must be in [-1, 1]")
    if (
        not math.isfinite(config.rgb_displacement_relative_tolerance)
        or config.rgb_displacement_relative_tolerance <= 0.0
    ):
        raise ValueError("RGB displacement relative tolerance must be positive")
    if (
        not math.isfinite(config.rgb_displacement_absolute_tolerance_px)
        or config.rgb_displacement_absolute_tolerance_px < 0.0
    ):
        raise ValueError("RGB displacement absolute tolerance must be non-negative")
    if (
        not math.isfinite(config.timestamp_tolerance_seconds)
        or config.timestamp_tolerance_seconds < 0.0
    ):
        raise ValueError("Timestamp tolerance must be finite and non-negative")
    if (
        not math.isfinite(config.classification_relative_error_tolerance)
        or not 0.0 < config.classification_relative_error_tolerance < 1.0
    ):
        raise ValueError("Classification tolerance must be finite and in (0, 1)")
    for delta in TIME_STEPS_SECONDS:
        for duration_name, duration in (
            ("still duration", config.still_duration_seconds),
            ("motion duration", config.motion_duration_seconds),
        ):
            if not math.isclose(
                duration / delta,
                round(duration / delta),
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"{duration_name} must be an integer number of {delta:g}s steps"
                )
    if config.principal_point_convention not in (
        "image_dimension_midpoint",
        "last_pixel_center",
    ):
        raise ValueError("Unsupported principal-point convention")
    if config.output_dir is not None and not isinstance(config.output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path or None")
    if not isinstance(config.preflight_only, bool):
        raise TypeError("preflight_only must be a bool")


def decode_optical_flow(
    raw_data: bytes | bytearray | memoryview,
    width: int,
    height: int,
) -> FlowArray:
    """Decode raw CARLA data as little-endian float32 pairs ``(x, y)``.

    The returned array is only a decoded representation. Its temporal unit is
    deliberately not inferred or converted here.
    """
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("Flow width and height must be positive integers")
    expected_size = width * height * 2 * np.dtype("<f4").itemsize
    if len(raw_data) != expected_size:
        raise ValueError(f"Expected {expected_size} flow bytes, got {len(raw_data)}")
    flow = np.frombuffer(raw_data, dtype="<f4").reshape(height, width, 2).copy()
    if not np.isfinite(flow).all():
        raise ValueError("Flow contains non-finite values")
    return flow


def camera_intrinsics(
    width: int,
    height: int,
    horizontal_fov_degrees: float,
    principal_point_convention: str = "image_dimension_midpoint",
) -> FloatArray:
    """Build a rectilinear pinhole matrix, keeping center choice explicit."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if not math.isfinite(horizontal_fov_degrees) or not 0.0 < horizontal_fov_degrees < 180.0:
        raise ValueError("Horizontal FOV must be finite and in (0, 180) degrees")
    focal = width / (2.0 * math.tan(math.radians(horizontal_fov_degrees) / 2.0))
    if principal_point_convention == "image_dimension_midpoint":
        center_x, center_y = width / 2.0, height / 2.0
    elif principal_point_convention == "last_pixel_center":
        center_x, center_y = (width - 1.0) / 2.0, (height - 1.0) / 2.0
    else:
        raise ValueError("Unsupported principal-point convention")
    return np.array(
        [[focal, 0.0, center_x], [0.0, focal, center_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def project_camera_points(
    points_camera: NDArray[np.floating[Any]],
    intrinsics: NDArray[np.floating[Any]],
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Project CARLA-local points (X forward, Y right, Z up) into pixels."""
    points = np.asarray(points_camera, dtype=np.float64)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("Camera points must have a final dimension of three")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Intrinsics must be a finite 3x3 matrix")
    if not np.isfinite(points).all():
        raise ValueError("Camera points must be finite")
    forward = points[..., 0]
    valid = forward > 1e-9
    pixels = np.full((*points.shape[:-1], 2), np.nan, dtype=np.float64)
    pixels[..., 0][valid] = (
        matrix[0, 0] * points[..., 1][valid] / forward[valid] + matrix[0, 2]
    )
    pixels[..., 1][valid] = (
        matrix[1, 2] - matrix[1, 1] * points[..., 2][valid] / forward[valid]
    )
    return pixels, valid


def transform_points(
    points: NDArray[np.floating[Any]],
    transform_matrix: NDArray[np.floating[Any]],
) -> FloatArray:
    """Apply a homogeneous 4x4 transform to points using column-vector math."""
    values = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 3:
        raise ValueError("Points must have a final dimension of three")
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Transform must be a finite 4x4 matrix")
    if not np.isfinite(values).all():
        raise ValueError("Points must be finite")
    homogeneous = np.concatenate(
        [values.reshape(-1, 3), np.ones((values.size // 3, 1))],
        axis=1,
    )
    transformed = homogeneous @ matrix.T
    return transformed[:, :3].reshape(values.shape)


def target_center_displacement_px(
    target_local_point: Sequence[float],
    target_to_world_start: NDArray[np.floating[Any]],
    target_to_world_end: NDArray[np.floating[Any]],
    camera_to_world_start: NDArray[np.floating[Any]],
    camera_to_world_end: NDArray[np.floating[Any]],
    intrinsics: NDArray[np.floating[Any]],
) -> tuple[FloatArray, bool]:
    """Project one fixed target landmark at two poses for a geometric reference."""
    point = np.asarray(target_local_point, dtype=np.float64)
    if point.shape != (3,):
        raise ValueError("Target landmark must contain exactly three coordinates")
    start_world = transform_points(point[None, :], target_to_world_start)[0]
    end_world = transform_points(point[None, :], target_to_world_end)[0]
    start_camera = transform_points(start_world[None, :], np.linalg.inv(camera_to_world_start))[0]
    end_camera = transform_points(end_world[None, :], np.linalg.inv(camera_to_world_end))[0]
    start_pixel, start_valid = project_camera_points(start_camera[None, :], intrinsics)
    end_pixel, end_valid = project_camera_points(end_camera[None, :], intrinsics)
    valid = bool(start_valid[0] and end_valid[0])
    if not valid:
        return np.full(2, np.nan, dtype=np.float64), False
    return end_pixel[0] - start_pixel[0], True


def build_interior_mask(
    polygon_pixels: NDArray[np.floating[Any]],
    width: int,
    height: int,
    margin_pixels: int,
) -> NDArray[np.bool_]:
    """Rasterize a target polygon and erode it to exclude boundary pixels."""
    polygon = np.asarray(polygon_pixels, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("Target polygon must have shape [N, 2] with N >= 3")
    if not np.isfinite(polygon).all():
        raise ValueError("Target polygon coordinates must be finite")
    if width <= 0 or height <= 0 or margin_pixels < 0:
        raise ValueError("Mask dimensions must be positive and margin non-negative")
    mask = np.zeros((height, width), dtype=np.uint8)
    vertices = np.rint(polygon).astype(np.int32)
    cv2.fillPoly(mask, [vertices], 1)
    if margin_pixels:
        kernel_size = 2 * margin_pixels + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
    return mask.astype(bool)


def track_rgb_landmarks(
    previous_bgr: NDArray[np.uint8],
    current_bgr: NDArray[np.uint8],
    previous_interior_mask: NDArray[np.bool_],
    current_interior_mask: NDArray[np.bool_],
    minimum_landmarks: int = 8,
) -> dict[str, Any]:
    """Estimate image displacement independently with corner tracking (LK)."""
    if previous_bgr.shape != current_bgr.shape or previous_bgr.ndim != 3:
        raise ValueError("RGB pair must have matching [height, width, channels] shapes")
    if previous_bgr.shape[2] < 3:
        raise ValueError("RGB frames must have at least three channels")
    expected_mask_shape = previous_bgr.shape[:2]
    if previous_interior_mask.shape != expected_mask_shape or current_interior_mask.shape != expected_mask_shape:
        raise ValueError("Interior masks must match RGB frame dimensions")
    if minimum_landmarks < 1:
        raise ValueError("Minimum landmark count must be positive")

    previous_gray = cv2.cvtColor(previous_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    mask = previous_interior_mask.astype(np.uint8) * 255
    corners = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask,
        blockSize=5,
    )
    if corners is None or len(corners) < minimum_landmarks:
        source_count = 0 if corners is None else int(len(corners))
        return {
            "valid": False,
            "landmark_count": source_count,
            "source_landmark_count": source_count,
            "tracked_landmark_count": 0,
            "tracking_success_ratio": 0.0,
            "median_displacement_px": None,
            "reason": "too_few_source_landmarks",
        }
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        corners,
        None,
        winSize=(21, 21),
        maxLevel=3,
    )
    if next_points is None or status is None:
        return {
            "valid": False,
            "landmark_count": 0,
            "source_landmark_count": int(len(corners)),
            "tracked_landmark_count": 0,
            "tracking_success_ratio": 0.0,
            "median_displacement_px": None,
            "reason": "tracker_returned_no_points",
        }
    source_points = corners.reshape(-1, 2)
    target_points = next_points.reshape(-1, 2)
    height, width = expected_mask_shape
    target_x = np.rint(target_points[:, 0]).astype(np.int64)
    target_y = np.rint(target_points[:, 1]).astype(np.int64)
    inside = (
        (target_x >= 0)
        & (target_x < width)
        & (target_y >= 0)
        & (target_y < height)
    )
    valid = status.reshape(-1).astype(bool) & inside
    valid_indices = np.flatnonzero(valid)
    valid[valid_indices] &= current_interior_mask[
        target_y[valid_indices],
        target_x[valid_indices],
    ]
    displacements = target_points[valid] - source_points[valid]
    if len(displacements) < minimum_landmarks:
        return {
            "valid": False,
            "landmark_count": int(len(displacements)),
            "source_landmark_count": int(len(corners)),
            "tracked_landmark_count": int(len(displacements)),
            "tracking_success_ratio": float(len(displacements) / len(corners)),
            "median_displacement_px": None,
            "reason": "too_few_tracked_interior_landmarks",
        }
    median = np.median(displacements, axis=0)
    return {
        "valid": True,
        "landmark_count": int(len(displacements)),
        "source_landmark_count": int(len(corners)),
        "tracked_landmark_count": int(len(displacements)),
        "tracking_success_ratio": float(len(displacements) / len(corners)),
        "median_displacement_px": [float(median[0]), float(median[1])],
        "median_absolute_deviation_px": [
            float(np.median(np.abs(displacements[:, axis] - median[axis])))
            for axis in range(2)
        ],
        "reason": None,
    }


def compare_vectors(
    flow_scaled_components: Sequence[float],
    reference_displacement_px: Sequence[float] | None,
    interval_seconds: float,
) -> dict[str, Any]:
    """Compare raw flow scaled by image dimensions without assigning units."""
    flow_vector = np.asarray(flow_scaled_components, dtype=np.float64)
    if flow_vector.shape != (2,) or not np.isfinite(flow_vector).all():
        raise ValueError("Scaled flow vector must contain two finite components")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0.0:
        raise ValueError("Interval must be finite and positive")
    if reference_displacement_px is None:
        return {
            "flow_scaled_components_unassigned_units": flow_vector.tolist(),
            "direction_cosine": None,
            "magnitude_ratio_to_displacement": None,
            "magnitude_ratio_to_rate": None,
        }
    reference = np.asarray(reference_displacement_px, dtype=np.float64)
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError("Reference displacement must contain two finite components")
    flow_magnitude = float(np.linalg.norm(flow_vector))
    displacement_magnitude = float(np.linalg.norm(reference))
    denom = flow_magnitude * displacement_magnitude
    cosine = (
        float(np.dot(flow_vector, reference) / denom)
        if denom > 1e-12
        else None
    )
    return {
        "flow_scaled_components_unassigned_units": flow_vector.tolist(),
        "reference_displacement_px": reference.tolist(),
        "reference_rate_px_per_second": (reference / interval_seconds).tolist(),
        "direction_cosine": cosine,
        "magnitude_ratio_to_displacement": (
            flow_magnitude / displacement_magnitude
            if displacement_magnitude > 1e-12
            else None
        ),
        "magnitude_ratio_to_rate": (
            flow_magnitude / (displacement_magnitude / interval_seconds)
            if displacement_magnitude > 1e-12
            else None
        ),
    }


def _vector_consistency(
    measured: Sequence[float] | None,
    reference: Sequence[float] | None,
    relative_tolerance: float,
    absolute_tolerance_px: float,
    minimum_direction_cosine: float,
) -> dict[str, Any]:
    if measured is None or reference is None:
        return {
            "valid": False,
            "reason": "missing measured or reference displacement",
            "relative_error": None,
            "absolute_error_px": None,
            "direction_cosine": None,
        }
    measured_vector = np.asarray(measured, dtype=np.float64)
    reference_vector = np.asarray(reference, dtype=np.float64)
    if (
        measured_vector.shape != (2,)
        or reference_vector.shape != (2,)
        or not np.isfinite(measured_vector).all()
        or not np.isfinite(reference_vector).all()
    ):
        return {
            "valid": False,
            "reason": "malformed displacement vector",
            "relative_error": None,
            "absolute_error_px": None,
            "direction_cosine": None,
        }
    error = float(np.linalg.norm(measured_vector - reference_vector))
    reference_magnitude = float(np.linalg.norm(reference_vector))
    measured_magnitude = float(np.linalg.norm(measured_vector))
    denominator = max(reference_magnitude, absolute_tolerance_px, 1e-9)
    cosine = (
        float(
            np.dot(measured_vector, reference_vector)
            / (measured_magnitude * reference_magnitude)
        )
        if measured_magnitude > 1e-9 and reference_magnitude > 1e-9
        else None
    )
    relative_error = error / denominator
    consistent_magnitude = (
        error <= absolute_tolerance_px or relative_error <= relative_tolerance
    )
    consistent_direction = (
        cosine is not None and cosine >= minimum_direction_cosine
    )
    return {
        "valid": bool(consistent_magnitude and consistent_direction),
        "reason": None
        if consistent_magnitude and consistent_direction
        else "magnitude or direction differs beyond configured tolerance",
        "relative_error": relative_error,
        "absolute_error_px": error,
        "direction_cosine": cosine,
        "magnitude_consistent": bool(consistent_magnitude),
        "direction_consistent": bool(consistent_direction),
    }


def evaluate_preflight(
    *,
    config: DiagnosticConfig,
    image_shape: tuple[int, int],
    still_target_pose_stable: bool,
    visible_target_bbox: tuple[int, int, int, int] | None,
    visible_target_pixel_count: int,
    landmark_result: Mapping[str, Any],
    measured_rgb_displacement_px: Sequence[float] | None,
    commanded_displacement_px: Sequence[float] | None,
    geometric_displacement_px: Sequence[float] | None,
) -> dict[str, Any]:
    """Apply explicit visibility, tracking, and displacement gates."""
    height, width = image_shape
    bbox_area = (
        0
        if visible_target_bbox is None
        else max(0, visible_target_bbox[2]) * max(0, visible_target_bbox[3])
    )
    area_fraction = bbox_area / float(width * height)
    source_count = int(landmark_result.get("source_landmark_count", 0))
    tracked_count = int(landmark_result.get("tracked_landmark_count", 0))
    success_ratio = float(landmark_result.get("tracking_success_ratio", 0.0))
    landmark_count_ok = (
        bool(landmark_result.get("valid"))
        and source_count >= config.minimum_preflight_landmarks
        and tracked_count >= config.minimum_preflight_landmarks
    )
    checks = {
        "target_stationary_during_still_frames": still_target_pose_stable,
        "target_visible": visible_target_pixel_count > 0 and visible_target_bbox is not None,
        "visible_target_area": (
            area_fraction >= config.minimum_target_bbox_area_fraction
        ),
        "sufficient_landmarks": landmark_count_ok,
        "tracking_success_ratio": (
            success_ratio >= config.minimum_landmark_tracking_success_ratio
        ),
        "rgb_matches_commanded_displacement": _vector_consistency(
            measured_rgb_displacement_px,
            commanded_displacement_px,
            config.rgb_displacement_relative_tolerance,
            config.rgb_displacement_absolute_tolerance_px,
            config.minimum_rgb_direction_cosine,
        ),
        "rgb_matches_geometric_displacement": _vector_consistency(
            measured_rgb_displacement_px,
            geometric_displacement_px,
            config.rgb_displacement_relative_tolerance,
            config.rgb_displacement_absolute_tolerance_px,
            config.minimum_rgb_direction_cosine,
        ),
    }
    passed = {
        name: (value if isinstance(value, bool) else bool(value["valid"]))
        for name, value in checks.items()
    }
    failures = [name for name, value in passed.items() if not value]
    return {
        "passed": not failures,
        "status": "VALID" if not failures else "INVALID",
        "checks": checks,
        "failed_checks": failures,
        "visible_target_bbox_xywh": (
            None if visible_target_bbox is None else list(visible_target_bbox)
        ),
        "visible_target_bbox_area_px": bbox_area,
        "visible_target_bbox_area_fraction": area_fraction,
        "visible_target_changed_pixel_count": int(visible_target_pixel_count),
        "source_landmark_count": source_count,
        "tracked_landmark_count": tracked_count,
        "tracking_success_ratio": success_ratio,
        "measured_rgb_displacement_px": (
            None
            if measured_rgb_displacement_px is None
            else list(map(float, measured_rgb_displacement_px))
        ),
        "commanded_displacement_px": (
            None
            if commanded_displacement_px is None
            else list(map(float, commanded_displacement_px))
        ),
        "geometric_displacement_px": (
            None
            if geometric_displacement_px is None
            else list(map(float, geometric_displacement_px))
        ),
    }


def build_rgb_change_mask(
    still_bgr: NDArray[np.uint8],
    moved_bgr: NDArray[np.uint8],
    search_mask: NDArray[np.bool_],
    threshold: int = 12,
) -> tuple[NDArray[np.bool_], tuple[int, int, int, int] | None]:
    """Find changed RGB pixels inside the projected target search region."""
    if still_bgr.shape != moved_bgr.shape or still_bgr.ndim != 3:
        raise ValueError("RGB preflight pair must have matching image shapes")
    if search_mask.shape != still_bgr.shape[:2]:
        raise ValueError("Target search mask must match RGB dimensions")
    if not 0 <= threshold <= 255:
        raise ValueError("RGB change threshold must be in [0, 255]")
    difference = cv2.absdiff(still_bgr[:, :, :3], moved_bgr[:, :, :3])
    changed = (np.max(difference, axis=2) >= threshold) & search_mask
    kernel = np.ones((3, 3), dtype=np.uint8)
    changed = cv2.morphologyEx(
        changed.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    ).astype(bool)
    ys, xs = np.nonzero(changed)
    if len(xs) == 0:
        return changed, None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return changed, (x0, y0, x1 - x0, y1 - y0)


def classify_temporal_basis(
    config_summaries: Sequence[Mapping[str, Any]],
    relative_error_tolerance: float,
    minimum_landmarks: int = 20,
    minimum_tracking_success_ratio: float = 0.6,
    minimum_steady_motion_samples: int = 4,
    rgb_displacement_relative_tolerance: float = 0.35,
    rgb_displacement_absolute_tolerance_px: float = 1.0,
    minimum_rgb_direction_cosine: float = 0.8,
) -> dict[str, Any]:
    """Classify units only from valid preflight and observed RGB motion."""
    if len(config_summaries) != len(TIME_STEPS_SECONDS):
        return {
            "label": "UNRESOLVED",
            "reason": "Both timestep configurations are required",
        }
    if not 0.0 < relative_error_tolerance < 1.0:
        raise ValueError("Relative error tolerance must be in (0, 1)")

    interval_names = (
        "candidate_previous_to_current",
        "candidate_current_to_next",
    )
    interval_results: dict[str, dict[str, Any]] = {}
    for interval_name in interval_names:
        candidates: dict[str, list[float]] = {
            "normalized_displacement_per_capture": [],
            "normalized_pixels_per_second": [],
        }
        config_sample_counts: list[int] = []
        failure_reasons: list[str] = []
        for summary in config_summaries:
            preflight = summary.get("preflight", {})
            if not preflight.get("passed", False):
                failure_reasons.append("preflight failed")
                break
            evidence = summary.get("interval_evidence", {}).get(interval_name, {})
            samples = evidence.get("steady_motion_samples", [])
            valid_samples: list[Mapping[str, Any]] = []
            for sample in samples:
                rgb_vector = sample.get("rgb_displacement_px")
                geometry_vector = sample.get("geometric_displacement_px")
                command_vector = sample.get("commanded_displacement_px")
                if (
                    not sample.get("rgb_valid", False)
                    or int(sample.get("rgb_landmark_count", 0)) < minimum_landmarks
                    or float(sample.get("rgb_tracking_success_ratio", 0.0))
                    < minimum_tracking_success_ratio
                ):
                    continue
                rgb_geometry = _vector_consistency(
                    rgb_vector,
                    geometry_vector,
                    rgb_displacement_relative_tolerance,
                    rgb_displacement_absolute_tolerance_px,
                    minimum_rgb_direction_cosine,
                )
                rgb_command = _vector_consistency(
                    rgb_vector,
                    command_vector,
                    rgb_displacement_relative_tolerance,
                    rgb_displacement_absolute_tolerance_px,
                    minimum_rgb_direction_cosine,
                )
                if rgb_geometry["valid"] and rgb_command["valid"]:
                    valid_samples.append(sample)
            if len(valid_samples) < minimum_steady_motion_samples:
                failure_reasons.append(
                    f"{summary.get('configuration', 'unknown')} has "
                    f"{len(valid_samples)} valid steady RGB samples; "
                    f"{minimum_steady_motion_samples} required"
                )
                break
            flow_magnitudes = [
                float(sample["flow_magnitude_unassigned_units"])
                for sample in valid_samples
            ]
            rgb_magnitudes = [
                float(np.linalg.norm(sample["rgb_displacement_px"]))
                for sample in valid_samples
            ]
            median_flow = float(np.median(flow_magnitudes))
            median_rgb_displacement = float(np.median(rgb_magnitudes))
            fixed_delta = float(summary["fixed_delta_seconds"])
            if (
                not math.isfinite(median_flow)
                or not math.isfinite(median_rgb_displacement)
                or median_rgb_displacement <= 1e-9
                or not math.isfinite(fixed_delta)
                or fixed_delta <= 0.0
            ):
                failure_reasons.append("invalid or zero steady-motion evidence")
                break
            candidates["normalized_displacement_per_capture"].append(
                abs(median_flow / median_rgb_displacement - 1.0)
            )
            candidates["normalized_pixels_per_second"].append(
                abs(median_flow / (median_rgb_displacement / fixed_delta) - 1.0)
            )
            config_sample_counts.append(len(valid_samples))

        if failure_reasons:
            interval_results[interval_name] = {
                "label": "UNRESOLVED",
                "reason": failure_reasons[0],
                "valid_steady_sample_counts": config_sample_counts,
            }
            continue
        fits = {
            name: all(error <= relative_error_tolerance for error in errors)
            for name, errors in candidates.items()
        }
        winners = [name for name, is_fit in fits.items() if is_fit]
        if len(winners) == 1:
            label = winners[0]
            reason = "Exactly one magnitude hypothesis fits both timesteps"
        elif len(winners) == 2:
            label = "AMBIGUOUS"
            reason = "Both magnitude hypotheses fit within tolerance"
        else:
            label = "UNRESOLVED"
            reason = "Neither magnitude hypothesis fits both timesteps"
        interval_results[interval_name] = {
            "label": label,
            "reason": reason,
            "relative_errors_by_hypothesis": candidates,
            "fits_by_hypothesis": fits,
            "valid_steady_sample_counts": config_sample_counts,
        }

    resolved_labels = {
        result["label"]
        for result in interval_results.values()
        if result["label"] not in ("UNRESOLVED", "AMBIGUOUS")
    }
    if len(resolved_labels) == 1:
        label = next(iter(resolved_labels))
        reason = "RGB-validated magnitude evidence supports this unit hypothesis"
    elif len(resolved_labels) > 1:
        label = "UNRESOLVED"
        reason = "Candidate intervals support contradictory unit hypotheses"
    else:
        label = "UNRESOLVED"
        reason = "Insufficient or contradictory RGB-validated evidence"
    return {
        "label": label,
        "reason": reason,
        "candidate_interval_results": interval_results,
        "relative_error_tolerance": relative_error_tolerance,
        "unit_classification_uses_flow_direction": False,
    }


def build_motion_schedule(
    fixed_delta_seconds: float,
    speed_mps: float,
    still_duration_seconds: float,
    motion_duration_seconds: float,
) -> list[tuple[str, float]]:
    """Produce still, forward, hold, reverse, and final-still samples.

    Each tuple contains the phase and lateral target offset from its initial
    position. Configurations use equal physical speed, not equal per-frame
    displacement.
    """
    values = (fixed_delta_seconds, speed_mps, still_duration_seconds, motion_duration_seconds)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("Schedule parameters must be finite and positive")
    still_steps = round(still_duration_seconds / fixed_delta_seconds)
    motion_steps = round(motion_duration_seconds / fixed_delta_seconds)
    if still_steps < 1 or motion_steps < 1:
        raise ValueError("Each schedule phase must contain at least one step")
    if not math.isclose(still_steps * fixed_delta_seconds, still_duration_seconds):
        raise ValueError("Still duration must be an integer number of steps")
    if not math.isclose(motion_steps * fixed_delta_seconds, motion_duration_seconds):
        raise ValueError("Motion duration must be an integer number of steps")
    travelled = speed_mps * motion_duration_seconds
    schedule: list[tuple[str, float]] = [
        ("startup_still", 0.0) for _ in range(still_steps)
    ]
    schedule.extend(
        ("move_positive", speed_mps * fixed_delta_seconds * step)
        for step in range(1, motion_steps + 1)
    )
    schedule.extend(
        ("hold_after_positive", travelled) for _ in range(still_steps)
    )
    schedule.extend(
        ("move_reverse", travelled - speed_mps * fixed_delta_seconds * step)
        for step in range(1, motion_steps + 1)
    )
    schedule.extend(("final_still", 0.0) for _ in range(still_steps))
    return schedule


def validate_synchronized_pair(
    rgb: Any,
    flow: Any,
    expected_frame: int,
    expected_timestamp: float,
    timestamp_tolerance_seconds: float,
) -> tuple[int, float]:
    """Require matching sensor IDs/times and the current world-tick identity."""
    try:
        rgb_frame = int(rgb.frame)
        flow_frame = int(flow.frame)
        rgb_timestamp = float(rgb.timestamp)
        flow_timestamp = float(flow.timestamp)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise DiagnosticError(f"Malformed sensor frame metadata: {exc}") from exc
    if rgb_frame != flow_frame or rgb_frame != expected_frame:
        raise DiagnosticError(
            f"Frame mismatch: rgb={rgb_frame}, flow={flow_frame}, world={expected_frame}"
        )
    if not all(math.isfinite(value) for value in (rgb_timestamp, flow_timestamp, expected_timestamp)):
        raise DiagnosticError("Sensor/world timestamps must be finite")
    if max(rgb_timestamp, flow_timestamp, expected_timestamp) - min(
        rgb_timestamp, flow_timestamp, expected_timestamp
    ) > timestamp_tolerance_seconds:
        raise DiagnosticError("RGB, flow, and world timestamps do not match")
    return rgb_frame, (rgb_timestamp + flow_timestamp) / 2.0


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _prepare_run_directory(output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(path.is_file() for path in output_dir.rglob("*")):
        raise FileExistsError(f"Refusing to overwrite diagnostic output: {output_dir}")
    directories = {
        name: output_dir / name
        for name in ("metadata", "config_A", "config_B")
    }
    for config_dir in (directories["config_A"], directories["config_B"]):
        for name in ("rgb", "rgb_raw", "optical_flow_raw", "analysis"):
            (config_dir / name).mkdir(parents=True, exist_ok=True)
    directories["metadata"].mkdir(parents=True, exist_ok=True)
    return directories


def _transform_to_dict(transform: Any) -> dict[str, Any]:
    location = transform.location
    rotation = transform.rotation
    return {
        "location": {
            "x": float(location.x),
            "y": float(location.y),
            "z": float(location.z),
        },
        "rotation_degrees": {
            "pitch": float(rotation.pitch),
            "yaw": float(rotation.yaw),
            "roll": float(rotation.roll),
        },
    }


def _transform_matrix(transform: Any) -> FloatArray:
    matrix = np.asarray(transform.get_matrix(), dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise DiagnosticError("CARLA transform did not provide a finite 4x4 matrix")
    return matrix


def _measurement_array(
    measurement: Any,
    width: int,
    height: int,
    fov_degrees: float,
) -> NDArray[np.uint8]:
    if int(measurement.width) != width or int(measurement.height) != height:
        raise DiagnosticError(
            f"Unexpected camera dimensions {measurement.width}x{measurement.height}"
        )
    if not math.isclose(
        float(measurement.fov),
        fov_degrees,
        abs_tol=1e-4,
        rel_tol=0.0,
    ):
        raise DiagnosticError(f"Unexpected camera FOV {measurement.fov}")
    expected = width * height * 4
    raw_data = measurement.raw_data
    if len(raw_data) != expected:
        raise DiagnosticError(f"Expected {expected} BGRA bytes, got {len(raw_data)}")
    return np.frombuffer(raw_data, dtype=np.uint8).reshape(height, width, 4).copy()


def _flow_summary(flow: FlowArray, mask: NDArray[np.bool_]) -> dict[str, Any]:
    if mask.shape != flow.shape[:2]:
        raise ValueError("Flow mask must match flow image dimensions")
    if not np.any(mask):
        return {"valid": False, "pixel_count": 0, "reason": "empty_target_interior"}
    vectors = flow[mask].astype(np.float64)
    magnitudes = np.linalg.norm(vectors, axis=1)
    med_vector = np.median(vectors, axis=0)
    return {
        "valid": True,
        "pixel_count": int(len(vectors)),
        "median_raw_xy": [float(med_vector[0]), float(med_vector[1])],
        "median_raw_magnitude": float(np.median(magnitudes)),
        "median_scaled_components_unassigned_units": [
            float(med_vector[0] * flow.shape[1]),
            float(med_vector[1] * flow.shape[0]),
        ],
        "median_scaled_magnitude_unassigned_units": float(
            np.linalg.norm(
                [med_vector[0] * flow.shape[1], med_vector[1] * flow.shape[0]]
            )
        ),
        "component_standard_deviation": [
            float(np.std(vectors[:, 0])),
            float(np.std(vectors[:, 1])),
        ],
        "out_of_documented_range_pixel_percentage": float(
            100.0 * np.count_nonzero(np.any(np.abs(vectors) > FLOW_COMPONENT_LIMIT, axis=1))
            / len(vectors)
        ),
    }


def _target_local_geometry(target: Any) -> tuple[FloatArray, FloatArray, float]:
    """Return local plane corners, center, and front-face X from target bounds.

    This assumes the advertisement's visible plane is its local Y-Z face and
    its local +X face is pointed toward the camera. The assumption is recorded
    in the run metadata and must be checked visually before interpreting data.
    """
    box = target.bounding_box
    extent = box.extent
    center = box.location
    front_x = float(center.x + extent.x)
    corners = np.array(
        [
            [front_x, center.y - extent.y, center.z - extent.z],
            [front_x, center.y + extent.y, center.z - extent.z],
            [front_x, center.y + extent.y, center.z + extent.z],
            [front_x, center.y - extent.y, center.z + extent.z],
        ],
        dtype=np.float64,
    )
    plane_center = np.array([front_x, center.y, center.z], dtype=np.float64)
    return corners, plane_center, front_x


def _project_world_polygon(
    polygon_local: FloatArray,
    target_to_world: FloatArray,
    camera_to_world: FloatArray,
    intrinsics: FloatArray,
) -> tuple[FloatArray, bool]:
    polygon_world = transform_points(polygon_local, target_to_world)
    polygon_camera = transform_points(polygon_world, np.linalg.inv(camera_to_world))
    pixels, valid = project_camera_points(polygon_camera, intrinsics)
    return pixels, bool(np.all(valid))


def warp_verified_visible_mask(
    source_mask: NDArray[np.bool_],
    source_polygon: NDArray[np.floating[Any]],
    destination_polygon: NDArray[np.floating[Any]],
    width: int,
    height: int,
    margin_pixels: int,
) -> NDArray[np.bool_]:
    """Warp RGB-verified target pixels with the measured planar geometry."""
    if source_mask.shape != (height, width):
        raise ValueError("Verified source mask must match requested image dimensions")
    source_quad = np.asarray(source_polygon, dtype=np.float32)
    destination_quad = np.asarray(destination_polygon, dtype=np.float32)
    if (
        source_quad.shape != (4, 2)
        or destination_quad.shape != (4, 2)
        or not np.isfinite(source_quad).all()
        or not np.isfinite(destination_quad).all()
    ):
        raise ValueError("Source and destination polygons must be finite 4x2 arrays")
    homography = cv2.getPerspectiveTransform(source_quad, destination_quad)
    warped = cv2.warpPerspective(
        source_mask.astype(np.uint8),
        homography,
        (width, height),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    destination_geometry = build_interior_mask(
        destination_quad,
        width,
        height,
        margin_pixels=0,
    )
    if margin_pixels:
        kernel = np.ones(
            (2 * margin_pixels + 1, 2 * margin_pixels + 1),
            dtype=np.uint8,
        )
        destination_geometry = cv2.erode(
            destination_geometry.astype(np.uint8),
            kernel,
            iterations=1,
        ).astype(bool)
    return warped & destination_geometry


def _commanded_displacement_px(
    target_local_point: Sequence[float],
    target_to_world_start: NDArray[np.floating[Any]],
    camera_to_world_start: NDArray[np.floating[Any]],
    camera_to_world_end: NDArray[np.floating[Any]],
    intrinsics: NDArray[np.floating[Any]],
    lateral_delta_m: float,
) -> tuple[FloatArray, bool]:
    """Project the requested lateral translation using camera-local +Y."""
    if not math.isfinite(lateral_delta_m):
        raise ValueError("Commanded lateral displacement must be finite")
    start = np.asarray(target_to_world_start, dtype=np.float64)
    camera_start = np.asarray(camera_to_world_start, dtype=np.float64)
    if start.shape != (4, 4) or camera_start.shape != (4, 4):
        raise ValueError("Target and camera transforms must be 4x4 matrices")
    target_end = start.copy()
    target_end[:3, 3] += camera_start[:3, 1] * lateral_delta_m
    return target_center_displacement_px(
        target_local_point,
        start,
        target_end,
        camera_start,
        camera_to_world_end,
        intrinsics,
    )


def _set_target_lateral_offset(
    target: Any,
    vehicle_transform: Any,
    carla: Any,
    config: DiagnosticConfig,
    front_x: float,
    lateral_offset_m: float,
) -> None:
    root = vehicle_transform.transform(
        carla.Location(
            x=CAMERA_MOUNT["x"] + config.target_distance_m + front_x,
            y=lateral_offset_m,
            z=CAMERA_MOUNT["z"],
        )
    )
    rotation = carla.Rotation(
        pitch=0.0,
        yaw=float(vehicle_transform.rotation.yaw) + 180.0,
        roll=0.0,
    )
    target.set_transform(carla.Transform(root, rotation))


def _spawn_attached_sensors(
    world: Any,
    carla: Any,
    vehicle: Any,
    camera_transform: Any,
    config: DiagnosticConfig,
    fixed_delta_seconds: float,
    owned_actors: list[Any],
    recorder: SensorCallbackRecorder,
) -> tuple[dict[str, Any], dict[str, queue.Queue[SensorMeasurementEvent]]]:
    library = world.get_blueprint_library()
    sensors: dict[str, Any] = {}
    for name, blueprint_id in (("rgb", RGB_BLUEPRINT), ("flow", FLOW_BLUEPRINT)):
        blueprint = library.find(blueprint_id)
        blueprint.set_attribute("image_size_x", str(config.width))
        blueprint.set_attribute("image_size_y", str(config.height))
        blueprint.set_attribute("fov", str(config.fov_degrees))
        blueprint.set_attribute(
            "sensor_tick",
            str(SENSOR_TICK_EVERY_SIMULATION_STEP),
        )
        sensor = world.spawn_actor(
            blueprint,
            camera_transform,
            attach_to=vehicle,
            attachment_type=carla.AttachmentType.Rigid,
        )
        if sensor is None:
            raise DiagnosticError(f"Could not spawn {name} camera")
        owned_actors.append(sensor)
        sensors[name] = sensor
        recorder.listen(name, sensor)
    return sensors, recorder.queues


def _advance_world(
    world: Any,
    config: DiagnosticConfig,
    sensors: Mapping[str, Any],
    recorder: SensorCallbackRecorder,
    pending: dict[str, dict[int, SensorMeasurementEvent]],
    phase: str,
    target: Any,
    target_lateral_offset_m: float | None,
) -> dict[str, Any]:
    """Advance exactly one world tick and collect callback arrivals non-blockingly."""
    world_frame = int(world.tick(config.connection_timeout_seconds))
    snapshot = world.get_snapshot()
    if int(snapshot.frame) != world_frame:
        raise DiagnosticError(
            f"world.tick returned {world_frame}, snapshot is {snapshot.frame}"
        )
    snapshot_timestamp = float(snapshot.timestamp.elapsed_seconds)
    if not math.isfinite(snapshot_timestamp):
        raise DiagnosticError("World snapshot timestamp is non-finite")
    target_transform = target.get_transform()
    target_dict = _transform_to_dict(target_transform)
    target_matrix = _transform_matrix(target_transform)
    recorder.record_tick(
        world_frame,
        snapshot_timestamp,
        phase,
        target_dict,
        target_lateral_offset_m,
    )
    recorder.drain_into(pending)
    return {
        "frame_id": world_frame,
        "timestamp": snapshot_timestamp,
        "phase": phase,
        "target_lateral_offset_command_m": target_lateral_offset_m,
        "target_transform": target_dict,
        "target_to_world_matrix": target_matrix.tolist(),
        "sensor_alive": recorder.sensor_alive(),
    }


def _resolve_scheduled_pairs(
    world: Any,
    config: DiagnosticConfig,
    fixed_delta_seconds: float,
    sensors: Mapping[str, Any],
    recorder: SensorCallbackRecorder,
    pending: dict[str, dict[int, SensorMeasurementEvent]],
    scheduled_contexts: Sequence[Mapping[str, Any]],
    target: Any,
) -> dict[int, tuple[SensorMeasurementEvent, SensorMeasurementEvent]]:
    """Pair only exact frame IDs, ticking a bounded number of times to flush callbacks."""
    expected_frames = [int(context["frame_id"]) for context in scheduled_contexts]
    expected_set = set(expected_frames)
    recorder.expected_frame_ids.update(expected_set)
    started = time.monotonic()
    wait_budget = min(config.sensor_timeout_seconds, MAX_CALLBACK_FLUSH_WAIT_SECONDS)
    deadline = started + wait_budget
    flush_ticks = 0

    def missing_by_sensor() -> dict[str, list[int]]:
        return {
            name: [frame for frame in expected_frames if frame not in pending[name]]
            for name in ("rgb", "flow")
        }

    recorder.drain_into(pending)
    missing = missing_by_sensor()
    while (
        any(missing.values())
        and flush_ticks < MAX_CALLBACK_FLUSH_TICKS
        and time.monotonic() < deadline
    ):
        flush_ticks += 1
        _advance_world(
            world,
            config,
            sensors,
            recorder,
            pending,
            "callback_flush",
            target,
            scheduled_contexts[-1].get("target_lateral_offset_command_m"),
        )
        missing = missing_by_sensor()
        if any(missing.values()):
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                # Waiting is only a short callback grace period; future ticks are
                # what allow render callbacks that depend on the next tick to run.
                for name in ("rgb", "flow"):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    try:
                        event = recorder.queues[name].get(
                            timeout=min(0.025, remaining)
                        )
                    except queue.Empty:
                        continue
                    recorder._store_event(name, event, pending)
                recorder.drain_into(pending)
                missing = missing_by_sensor()

    callback_errors = list(recorder.callback_errors)
    duplicate_expected = {
        name: sorted(
            recorder.duplicate_frame_ids[name] & recorder.expected_frame_ids
        )
        for name in ("rgb", "flow")
    }
    out_of_order = list(recorder.out_of_order_callbacks)
    extras = {
        name: sorted(
            recorder._seen_frame_ids[name] - recorder.expected_frame_ids
        )
        for name in ("rgb", "flow")
    }
    elapsed = time.monotonic() - started
    summary = {
        "expected_frame_ids": expected_frames,
        "all_expected_frame_ids": sorted(recorder.expected_frame_ids),
        "missing_frame_ids": missing,
        "pending_frame_ids": {
            name: sorted(pending[name])
            for name in ("rgb", "flow")
        },
        "duplicate_expected_frame_ids": duplicate_expected,
        "out_of_order_callbacks": out_of_order,
        "additional_received_frame_ids": extras,
        "latest_received": recorder.latest_received,
        "queue_lengths": recorder.queue_lengths(),
        "sensor_alive": recorder.sensor_alive(),
        "latest_world_frame": recorder.latest_world_frame,
        "latest_world_timestamp": recorder.latest_world_timestamp,
        "world_tick_count": recorder.tick_count,
        "callback_flush_ticks": flush_ticks,
        "elapsed_wait_seconds": elapsed,
        "callback_errors": callback_errors,
    }
    recorder.write_summary(summary)

    if any(missing.values()) or any(duplicate_expected.values()) or callback_errors:
        raise DiagnosticError(
            "Sensor synchronization failed: "
            + json.dumps(summary, allow_nan=False, sort_keys=True)
        )

    context_by_frame = {int(context["frame_id"]): context for context in scheduled_contexts}
    pairs: dict[int, tuple[SensorMeasurementEvent, SensorMeasurementEvent]] = {}
    previous_timestamp: float | None = None
    for frame_id in expected_frames:
        rgb_event = pending["rgb"].pop(frame_id)
        flow_event = pending["flow"].pop(frame_id)
        context = context_by_frame[frame_id]
        validate_synchronized_pair(
            rgb_event,
            flow_event,
            frame_id,
            float(context["timestamp"]),
            config.timestamp_tolerance_seconds,
        )
        if previous_timestamp is not None and not math.isclose(
            float(context["timestamp"]) - previous_timestamp,
            fixed_delta_seconds,
            rel_tol=0.0,
            abs_tol=config.timestamp_tolerance_seconds,
        ):
            raise DiagnosticError(
                f"World timestamp interval for scheduled frames is not "
                f"{fixed_delta_seconds:g}s at frame {frame_id}"
            )
        previous_timestamp = float(context["timestamp"])
        pairs[frame_id] = (rgb_event, flow_event)
    return pairs


def _persist_pair(
    config_dir: Path,
    prefix: str,
    frame_id: int,
    rgb_event: SensorMeasurementEvent,
    flow_event: SensorMeasurementEvent,
    config: DiagnosticConfig,
    archive_directory: Path,
    raw_paths: Mapping[str, str],
) -> tuple[dict[str, str], NDArray[np.uint8], FlowArray, int, int]:
    """Load archived payloads for one exact pair without retaining callback images."""
    stem = f"{prefix + '_' if prefix else ''}frame_{frame_id:08d}"
    rgb_raw_relative = Path(raw_paths["rgb_bgra_raw"])
    rgb_png_relative = Path("rgb") / f"{stem}.png"
    flow_raw_relative = Path(raw_paths["optical_flow_float32_raw"])
    if rgb_event.frame_id != frame_id or flow_event.frame_id != frame_id:
        raise DiagnosticError(f"Refusing to persist mismatched callback pair at frame {frame_id}")
    if (
        rgb_event.raw_relative_path is None
        or flow_event.raw_relative_path is None
        or not (archive_directory / rgb_event.raw_relative_path).is_file()
        or not (archive_directory / flow_event.raw_relative_path).is_file()
    ):
        raise DiagnosticError(f"Archived callback raw file is missing at frame {frame_id}")
    rgb_raw = (archive_directory / rgb_event.raw_relative_path).read_bytes()
    flow_raw = (archive_directory / flow_event.raw_relative_path).read_bytes()
    expected_rgb_bytes = config.width * config.height * 4
    if (
        rgb_event.width != config.width
        or rgb_event.height != config.height
        or rgb_event.fov is None
        or not math.isclose(
            rgb_event.fov,
            config.fov_degrees,
            abs_tol=1e-4,
            rel_tol=0.0,
        )
        or len(rgb_raw) != expected_rgb_bytes
    ):
        raise DiagnosticError("RGB callback metadata or raw byte count does not match configuration")
    if (
        flow_event.width != config.width
        or flow_event.height != config.height
        or flow_event.fov is None
        or not math.isclose(
            flow_event.fov,
            config.fov_degrees,
            abs_tol=1e-4,
            rel_tol=0.0,
        )
    ):
        raise DiagnosticError("Optical-flow camera metadata does not match configuration")
    rgb_bgra = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(
        config.height, config.width, 4
    ).copy()
    flow = decode_optical_flow(flow_raw, config.width, config.height)
    _write_rgb_png(config_dir / rgb_png_relative, rgb_bgra)
    return (
        {
            "rgb_bgra_raw": str(rgb_raw_relative),
            "rgb_png": str(rgb_png_relative),
            "optical_flow_float32_raw": str(flow_raw_relative),
        },
        rgb_bgra,
        flow,
        len(rgb_raw),
        len(flow_raw),
    )


def _run_visual_preflight(
    world: Any,
    carla: Any,
    vehicle: Any,
    target: Any,
    camera_mount_transform: Any,
    target_corners_local: FloatArray,
    target_center_local: FloatArray,
    front_x: float,
    config: DiagnosticConfig,
    config_dir: Path,
    fixed_delta_seconds: float,
    sensors: Mapping[str, Any],
    recorder: SensorCallbackRecorder,
    pending: dict[str, dict[int, SensorMeasurementEvent]],
) -> dict[str, Any]:
    """Capture still and commanded-motion samples, then gate full collection."""
    preflight_dir = config_dir / "preflight"
    (preflight_dir / "rgb").mkdir(parents=True, exist_ok=True)
    manifest_path = preflight_dir / "frames.jsonl"
    intrinsics = camera_intrinsics(
        config.width,
        config.height,
        config.fov_degrees,
        config.principal_point_convention,
    )
    rows: list[dict[str, Any]] = []
    bgr_frames: list[NDArray[np.uint8]] = []
    expected_camera_matrix: FloatArray | None = None
    scheduled_contexts: list[dict[str, Any]] = []

    def capture(phase: str, offset_m: float) -> dict[str, Any]:
        _set_target_lateral_offset(
            target,
            vehicle.get_transform(),
            carla,
            config,
            front_x,
            offset_m,
        )
        context = _advance_world(
            world,
            config,
            sensors,
            recorder,
            pending,
            phase,
            target,
            offset_m,
        )
        scheduled_contexts.append(context)
        return context

    for _ in range(config.preflight_still_frames):
        capture("preflight_still", 0.0)

    move_distance_m = (
        config.target_speed_mps
        * fixed_delta_seconds
        * config.preflight_move_steps
    )
    for step in range(1, config.preflight_move_steps + 1):
        capture(
            "preflight_move",
            config.target_speed_mps * fixed_delta_seconds * step,
        )

    pairs = _resolve_scheduled_pairs(
        world,
        config,
        fixed_delta_seconds,
        sensors,
        recorder,
        pending,
        scheduled_contexts,
        target,
    )
    for context in scheduled_contexts:
        frame_id = int(context["frame_id"])
        timestamp = float(context["timestamp"])
        rgb_event, flow_event = pairs[frame_id]
        raw_paths = {
            "rgb_bgra_raw": _relative_callback_path(
                rgb_event, preflight_dir, config_dir
            ),
            "optical_flow_float32_raw": _relative_callback_path(
                flow_event, preflight_dir, config_dir
            ),
        }
        files, rgb_bgra, _flow, rgb_bytes, flow_bytes = _persist_pair(
            preflight_dir,
            "preflight",
            frame_id,
            rgb_event,
            flow_event,
            config,
            archive_directory=config_dir,
            raw_paths=raw_paths,
        )
        target_transform = context["target_transform"]
        rgb_transform = rgb_event.transform
        flow_transform = flow_event.transform
        if (
            rgb_transform is None
            or flow_transform is None
            or rgb_event.transform_matrix is None
            or flow_event.transform_matrix is None
        ):
            raise DiagnosticError(f"Missing camera transform metadata at frame {frame_id}")
        target_matrix = np.asarray(
            context["target_to_world_matrix"],
            dtype=np.float64,
        )
        rgb_matrix = np.asarray(rgb_event.transform_matrix, dtype=np.float64)
        flow_matrix = np.asarray(flow_event.transform_matrix, dtype=np.float64)
        if not np.allclose(rgb_matrix, flow_matrix, rtol=0.0, atol=1e-4):
            raise DiagnosticError("Preflight RGB and flow camera transforms differ")
        if expected_camera_matrix is None:
            expected_camera_matrix = rgb_matrix.copy()
        elif not np.allclose(rgb_matrix, expected_camera_matrix, rtol=0.0, atol=1e-4):
            raise DiagnosticError("Preflight camera transform changed")
        row = _frame_manifest_row(
            frame_id,
            timestamp,
            str(context["phase"]),
            target_transform,
            rgb_transform,
            flow_transform,
            target_matrix,
            rgb_matrix,
            flow_matrix,
            files["rgb_bgra_raw"],
            files["rgb_png"],
            files["optical_flow_float32_raw"],
            rgb_bytes,
            flow_bytes,
        )
        offset_m = float(context["target_lateral_offset_command_m"])
        row["target_lateral_offset_command_m"] = offset_m
        row["target_plane_corners_local"] = target_corners_local.tolist()
        row["target_plane_center_local"] = target_center_local.tolist()
        row["fixed_delta_seconds"] = fixed_delta_seconds
        row["sensor_tick_seconds"] = SENSOR_TICK_EVERY_SIMULATION_STEP
        with manifest_path.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(row, allow_nan=False) + "\n")
            manifest.flush()
        rows.append(row)
        bgr = cv2.cvtColor(rgb_bgra, cv2.COLOR_BGRA2BGR)
        bgr_frames.append(bgr)

    still_row = rows[config.preflight_still_frames - 1]
    moved_row = rows[-1]
    first_still_target_matrix = np.asarray(
        rows[0]["target_to_world_matrix"],
        dtype=np.float64,
    )
    still_target_pose_stable = all(
        np.allclose(
            np.asarray(row["target_to_world_matrix"], dtype=np.float64),
            first_still_target_matrix,
            rtol=0.0,
            atol=1e-4,
        )
        for row in rows[: config.preflight_still_frames]
    )
    still_bgr = bgr_frames[config.preflight_still_frames - 1]
    moved_bgr = bgr_frames[-1]
    source_polygon, source_in_front = _project_world_polygon(
        target_corners_local,
        np.asarray(still_row["target_to_world_matrix"], dtype=np.float64),
        np.asarray(still_row["camera_to_world_matrices"]["rgb"], dtype=np.float64),
        intrinsics,
    )
    destination_polygon, destination_in_front = _project_world_polygon(
        target_corners_local,
        np.asarray(moved_row["target_to_world_matrix"], dtype=np.float64),
        np.asarray(moved_row["camera_to_world_matrices"]["rgb"], dtype=np.float64),
        intrinsics,
    )
    if source_in_front and destination_in_front:
        source_geometry = build_interior_mask(
            source_polygon, config.width, config.height, margin_pixels=0
        )
        destination_geometry = build_interior_mask(
            destination_polygon, config.width, config.height, margin_pixels=0
        )
        search_mask = source_geometry | destination_geometry
    else:
        source_geometry = np.zeros((config.height, config.width), dtype=bool)
        destination_geometry = source_geometry.copy()
        search_mask = source_geometry.copy()
    changed_mask, visible_bbox = build_rgb_change_mask(
        still_bgr,
        moved_bgr,
        search_mask,
    )
    dilation = cv2.dilate(
        changed_mask.astype(np.uint8),
        np.ones((5, 5), dtype=np.uint8),
        iterations=1,
    ).astype(bool)
    source_visible = source_geometry & dilation
    destination_visible = destination_geometry & dilation
    landmark_result = track_rgb_landmarks(
        still_bgr,
        moved_bgr,
        source_visible,
        destination_visible,
        minimum_landmarks=config.minimum_preflight_landmarks,
    )
    measured_displacement = landmark_result.get("median_displacement_px")
    target_start_matrix = np.asarray(
        still_row["target_to_world_matrix"],
        dtype=np.float64,
    )
    target_end_matrix = np.asarray(
        moved_row["target_to_world_matrix"],
        dtype=np.float64,
    )
    camera_start_matrix = np.asarray(
        still_row["camera_to_world_matrices"]["rgb"],
        dtype=np.float64,
    )
    camera_end_matrix = np.asarray(
        moved_row["camera_to_world_matrices"]["rgb"],
        dtype=np.float64,
    )
    geometric_displacement, geometry_valid = target_center_displacement_px(
        target_center_local,
        target_start_matrix,
        target_end_matrix,
        camera_start_matrix,
        camera_end_matrix,
        intrinsics,
    )
    commanded_displacement, command_valid = _commanded_displacement_px(
        target_center_local,
        target_start_matrix,
        camera_start_matrix,
        camera_end_matrix,
        intrinsics,
        move_distance_m,
    )
    result = evaluate_preflight(
        config=config,
        image_shape=(config.height, config.width),
        still_target_pose_stable=still_target_pose_stable,
        visible_target_bbox=visible_bbox,
        visible_target_pixel_count=int(np.count_nonzero(changed_mask)),
        landmark_result=landmark_result,
        measured_rgb_displacement_px=measured_displacement,
        commanded_displacement_px=(
            commanded_displacement.tolist() if command_valid else None
        ),
        geometric_displacement_px=(
            geometric_displacement.tolist() if geometry_valid else None
        ),
    )
    result["status"] = "VALID" if result["passed"] else "INVALID"
    result["fixed_delta_seconds"] = fixed_delta_seconds
    result["sensor_tick_seconds"] = SENSOR_TICK_EVERY_SIMULATION_STEP
    result["target_speed_mps"] = config.target_speed_mps
    result["commanded_lateral_displacement_m"] = move_distance_m
    result["still_frame_ids"] = [
        row["frame_id"] for row in rows[: config.preflight_still_frames]
    ]
    result["motion_frame_ids"] = [
        row["frame_id"] for row in rows[config.preflight_still_frames :]
    ]
    result["frame_count"] = len(rows)
    result["camera_to_world_matrix_reference"] = (
        None
        if expected_camera_matrix is None
        else expected_camera_matrix.tolist()
    )
    result["landmark_measurements"] = landmark_result
    result["target_source_polygon_px"] = (
        source_polygon.tolist() if source_in_front else None
    )
    result["target_destination_polygon_px"] = (
        destination_polygon.tolist() if destination_in_front else None
    )
    result["failed_checks"] = list(result["failed_checks"])

    # Use the RGB-observed motion bounding box clipped to the geometric
    # source face, then warp it by measured target-plane geometry per frame.
    verified_mask = np.zeros((config.height, config.width), dtype=np.uint8)
    if visible_bbox is not None and source_in_front:
        x, y, bbox_width, bbox_height = visible_bbox
        cv2.rectangle(
            verified_mask,
            (x, y),
            (x + bbox_width - 1, y + bbox_height - 1),
            1,
            thickness=-1,
        )
        verified_mask = (verified_mask.astype(bool) & source_geometry).astype(np.uint8)
    mask_path = preflight_dir / "verified_visible_mask.npy"
    polygon_path = preflight_dir / "verified_reference_polygon.npy"
    np.save(mask_path, verified_mask.astype(bool), allow_pickle=False)
    polygon_to_save = (
        source_polygon.astype(np.float32)
        if source_in_front
        else np.zeros((4, 2), dtype=np.float32)
    )
    np.save(polygon_path, polygon_to_save, allow_pickle=False)
    result["verified_visible_mask_file"] = str(mask_path.relative_to(config_dir))
    result["verified_reference_polygon_file"] = str(polygon_path.relative_to(config_dir))
    overlay = moved_bgr.copy()
    if visible_bbox is not None:
        x, y, bbox_width, bbox_height = visible_bbox
        cv2.rectangle(
            overlay,
            (x, y),
            (x + bbox_width - 1, y + bbox_height - 1),
            (0, 255, 0),
            2,
        )
    preview_path = preflight_dir / "preflight_visibility_overlay.png"
    if not cv2.imwrite(str(preview_path), overlay):
        raise OSError(f"Could not write preflight overlay: {preview_path}")
    result["visibility_overlay_file"] = str(preview_path.relative_to(config_dir))
    result["sample_rows"] = rows
    _atomic_json(preflight_dir / "preflight_report.json", result)

    if result["passed"]:
        _set_target_lateral_offset(
            target,
            vehicle.get_transform(),
            carla,
            config,
            front_x,
            0.0,
        )
        # Preserve a still sample after returning to the origin before the
        # primary schedule begins; no preflight sample is discarded.
        reset_context = _advance_world(
            world,
            config,
            sensors,
            recorder,
            pending,
            "preflight_reset",
            target,
            0.0,
        )
        reset_pairs = _resolve_scheduled_pairs(
            world,
            config,
            fixed_delta_seconds,
            sensors,
            recorder,
            pending,
            [reset_context],
            target,
        )
        frame_id = int(reset_context["frame_id"])
        rgb_event, flow_event = reset_pairs[frame_id]
        raw_paths = {
            "rgb_bgra_raw": _relative_callback_path(
                rgb_event, preflight_dir, config_dir
            ),
            "optical_flow_float32_raw": _relative_callback_path(
                flow_event, preflight_dir, config_dir
            ),
        }
        files, rgb_bgra, _flow, rgb_bytes, flow_bytes = _persist_pair(
            preflight_dir,
            "preflight",
            frame_id,
            rgb_event,
            flow_event,
            config,
            archive_directory=config_dir,
            raw_paths=raw_paths,
        )
        if (
            rgb_event.transform is None
            or flow_event.transform is None
            or rgb_event.transform_matrix is None
            or flow_event.transform_matrix is None
        ):
            raise DiagnosticError(f"Missing reset camera transform at frame {frame_id}")
        rgb_matrix = np.asarray(rgb_event.transform_matrix, dtype=np.float64)
        flow_matrix = np.asarray(flow_event.transform_matrix, dtype=np.float64)
        if not np.allclose(rgb_matrix, flow_matrix, rtol=0.0, atol=1e-4):
            raise DiagnosticError("Preflight reset RGB and flow camera transforms differ")
        if expected_camera_matrix is not None and not np.allclose(
            rgb_matrix,
            expected_camera_matrix,
            rtol=0.0,
            atol=1e-4,
        ):
            raise DiagnosticError("Preflight camera transform changed during reset")
        reset_row = _frame_manifest_row(
            frame_id,
            float(reset_context["timestamp"]),
            "preflight_reset",
            reset_context["target_transform"],
            rgb_event.transform,
            flow_event.transform,
            np.asarray(reset_context["target_to_world_matrix"], dtype=np.float64),
            rgb_matrix,
            flow_matrix,
            files["rgb_bgra_raw"],
            files["rgb_png"],
            files["optical_flow_float32_raw"],
            rgb_bytes,
            flow_bytes,
        )
        reset_row["target_lateral_offset_command_m"] = 0.0
        reset_row["target_plane_corners_local"] = target_corners_local.tolist()
        reset_row["target_plane_center_local"] = target_center_local.tolist()
        reset_row["fixed_delta_seconds"] = fixed_delta_seconds
        reset_row["sensor_tick_seconds"] = SENSOR_TICK_EVERY_SIMULATION_STEP
        with manifest_path.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(reset_row, allow_nan=False) + "\n")
            manifest.flush()
        result["sample_rows"].append(reset_row)
        result["reset_frame_id"] = frame_id
        result["frame_count"] = len(result["sample_rows"])
        _atomic_json(preflight_dir / "preflight_report.json", result)
    result["last_world_timestamp"] = recorder.latest_world_timestamp
    result["synchronization_log_file"] = str(
        recorder.log_path.relative_to(config_dir)
    )
    result["synchronization_summary_file"] = str(
        (config_dir / "sync_diagnostics.json").relative_to(config_dir)
    )
    _atomic_json(preflight_dir / "preflight_report.json", result)
    return result


def _write_rgb_png(path: Path, bgra: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgra):
        raise OSError(f"Could not write RGB PNG: {path}")


def _frame_manifest_row(
    frame_id: int,
    timestamp: float,
    phase: str,
    target_transform: Mapping[str, Any],
    rgb_camera_transform: Mapping[str, Any],
    flow_camera_transform: Mapping[str, Any],
    target_transform_matrix: FloatArray,
    rgb_camera_transform_matrix: FloatArray,
    flow_camera_transform_matrix: FloatArray,
    rgb_raw_path: str,
    rgb_png_path: str,
    flow_raw_path: str,
    rgb_raw_bytes: int,
    flow_raw_bytes: int,
) -> dict[str, Any]:
    return {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "phase": phase,
        "target_transform": dict(target_transform),
        "camera_transforms": {
            "rgb": dict(rgb_camera_transform),
            "optical_flow": dict(flow_camera_transform),
        },
        "target_to_world_matrix": target_transform_matrix.tolist(),
        "camera_to_world_matrices": {
            "rgb": rgb_camera_transform_matrix.tolist(),
            "optical_flow": flow_camera_transform_matrix.tolist(),
        },
        "files": {
            "rgb_bgra_raw": rgb_raw_path,
            "rgb_png": rgb_png_path,
            "optical_flow_float32_raw": flow_raw_path,
        },
        "raw_byte_counts": {
            "rgb_bgra": rgb_raw_bytes,
            "optical_flow": flow_raw_bytes,
        },
    }


def _collect_configuration(
    world: Any,
    carla: Any,
    vehicle: Any,
    target: Any,
    camera_mount_transform: Any,
    target_corners_local: FloatArray,
    target_center_local: FloatArray,
    front_x: float,
    config: DiagnosticConfig,
    directories: Mapping[str, Path],
    label: str,
    fixed_delta_seconds: float,
    owned_actors: list[Any],
    preflight_only: bool = False,
) -> dict[str, Any]:
    config_dir = directories[f"config_{label}"]
    recorder = SensorCallbackRecorder(
        config_dir,
        config.max_pending_callback_events,
    )
    pending: dict[str, dict[int, SensorMeasurementEvent]] = {
        "rgb": {},
        "flow": {},
    }
    try:
        return _collect_configuration_impl(
            world,
            carla,
            vehicle,
            target,
            camera_mount_transform,
            target_corners_local,
            target_center_local,
            front_x,
            config,
            directories,
            label,
            fixed_delta_seconds,
            owned_actors,
            recorder,
            pending,
            preflight_only,
        )
    finally:
        if recorder._closed:
            recorder.assert_finalized_integrity()
        else:
            recorder.finalize(pending)


def _collect_configuration_impl(
    world: Any,
    carla: Any,
    vehicle: Any,
    target: Any,
    camera_mount_transform: Any,
    target_corners_local: FloatArray,
    target_center_local: FloatArray,
    front_x: float,
    config: DiagnosticConfig,
    directories: Mapping[str, Path],
    label: str,
    fixed_delta_seconds: float,
    owned_actors: list[Any],
    recorder: SensorCallbackRecorder,
    pending: dict[str, dict[int, SensorMeasurementEvent]],
    preflight_only: bool = False,
) -> dict[str, Any]:
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = fixed_delta_seconds
    if bool(getattr(settings, "substepping", False)):
        substep_delta = float(settings.max_substep_delta_time)
        if substep_delta <= 0.0:
            raise DiagnosticError("World max_substep_delta_time must be positive")
        needed = math.ceil(fixed_delta_seconds / substep_delta)
        settings.max_substeps = max(int(settings.max_substeps), needed)
    world.apply_settings(settings)

    config_dir = directories[f"config_{label}"]
    config_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config_dir / "frames.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    sensors, _queues = _spawn_attached_sensors(
        world,
        carla,
        vehicle,
        camera_mount_transform,
        config,
        fixed_delta_seconds,
        owned_actors,
        recorder,
    )
    preflight = _run_visual_preflight(
        world,
        carla,
        vehicle,
        target,
        camera_mount_transform,
        target_corners_local,
        target_center_local,
        front_x,
        config,
        config_dir,
        fixed_delta_seconds,
        sensors,
        recorder,
        pending,
    )
    if not preflight["passed"]:
        recorder.finalize(pending)
        recorder.assert_finalized_integrity()
    elif preflight_only:
        recorder.finalize(pending)
        recorder.assert_finalized_integrity()

    if not preflight["passed"]:
        invalid_analysis = {
            "configuration": label,
            "status": "INVALID",
            "fixed_delta_seconds": fixed_delta_seconds,
            "frame_count": 0,
            "preflight": preflight,
            "temporal_basis_assessment": {
                "label": "UNRESOLVED",
                "reason": "Visual preflight failed; optical-flow units were not assessed",
            },
            "flow_frame_comparisons": [],
        }
        _atomic_json(config_dir / "analysis" / "analysis.json", invalid_analysis)
        return invalid_analysis
    if preflight_only:
        preflight_analysis = {
            "configuration": label,
            "status": "PREFLIGHT_COMPLETE",
            "fixed_delta_seconds": fixed_delta_seconds,
            "frame_count": 0,
            "preflight": preflight,
            "temporal_basis_assessment": {
                "label": "UNRESOLVED",
                "reason": "Preflight-only mode does not collect steady-motion evidence",
            },
            "flow_frame_comparisons": [],
        }
        _atomic_json(config_dir / "analysis" / "analysis.json", preflight_analysis)
        return preflight_analysis

    schedule = build_motion_schedule(
        fixed_delta_seconds,
        config.target_speed_mps,
        config.still_duration_seconds,
        config.motion_duration_seconds,
    )
    frame_rows: list[dict[str, Any]] = []
    camera_matrix_expected = (
        np.asarray(preflight["camera_to_world_matrix_reference"], dtype=np.float64)
        if preflight.get("camera_to_world_matrix_reference") is not None
        else None
    )
    intrinsics = camera_intrinsics(
        config.width,
        config.height,
        config.fov_degrees,
        config.principal_point_convention,
    )

    scheduled_contexts: list[dict[str, Any]] = []
    for phase, lateral_offset in schedule:
        _set_target_lateral_offset(
            target,
            vehicle.get_transform(),
            carla,
            config,
            front_x,
            lateral_offset,
        )
        scheduled_contexts.append(
            _advance_world(
                world,
                config,
                sensors,
                recorder,
                pending,
                phase,
                target,
                lateral_offset,
            )
        )

    pairs = _resolve_scheduled_pairs(
        world,
        config,
        fixed_delta_seconds,
        sensors,
        recorder,
        pending,
        scheduled_contexts,
        target,
    )
    recorder.finalize(pending)
    recorder.assert_finalized_integrity()
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for context in scheduled_contexts:
            frame_id = int(context["frame_id"])
            timestamp = float(context["timestamp"])
            phase = str(context["phase"])
            lateral_offset = float(context["target_lateral_offset_command_m"])
            rgb_event, flow_event = pairs[frame_id]
            raw_paths = {
                "rgb_bgra_raw": _relative_callback_path(
                    rgb_event, config_dir, config_dir
                ),
                "optical_flow_float32_raw": _relative_callback_path(
                    flow_event, config_dir, config_dir
                ),
            }
            files, _rgb_bgra, _flow, rgb_raw_bytes, flow_raw_bytes = _persist_pair(
                config_dir,
                "",
                frame_id,
                rgb_event,
                flow_event,
                config,
                archive_directory=config_dir,
                raw_paths=raw_paths,
            )

            target_transform = context["target_transform"]
            rgb_camera_transform = rgb_event.transform
            flow_camera_transform = flow_event.transform
            if (
                rgb_camera_transform is None
                or flow_camera_transform is None
                or rgb_event.transform_matrix is None
                or flow_event.transform_matrix is None
            ):
                raise DiagnosticError(f"Missing camera transform metadata at frame {frame_id}")
            target_matrix = np.asarray(
                context["target_to_world_matrix"],
                dtype=np.float64,
            )
            camera_matrix = np.asarray(rgb_event.transform_matrix, dtype=np.float64)
            flow_camera_matrix = np.asarray(flow_event.transform_matrix, dtype=np.float64)
            if not np.allclose(camera_matrix, flow_camera_matrix, rtol=0.0, atol=1e-4):
                raise DiagnosticError("RGB and flow camera transforms differ")
            if camera_matrix_expected is None:
                camera_matrix_expected = camera_matrix.copy()
            elif not np.allclose(camera_matrix, camera_matrix_expected, rtol=0.0, atol=1e-4):
                raise DiagnosticError("RGB camera transform changed during a run")
            row = _frame_manifest_row(
                frame_id,
                timestamp,
                phase,
                target_transform,
                rgb_camera_transform,
                flow_camera_transform,
                target_matrix,
                camera_matrix,
                flow_camera_matrix,
                files["rgb_bgra_raw"],
                files["rgb_png"],
                files["optical_flow_float32_raw"],
                rgb_raw_bytes,
                flow_raw_bytes,
            )
            row["target_lateral_offset_command_m"] = lateral_offset
            row["target_plane_corners_local"] = target_corners_local.tolist()
            row["target_plane_center_local"] = target_center_local.tolist()
            row["fixed_delta_seconds"] = fixed_delta_seconds
            row["sensor_tick_seconds"] = SENSOR_TICK_EVERY_SIMULATION_STEP
            row["target_plane_projection_assumption"] = (
                "local Y-Z face, local +X toward the camera"
            )
            manifest.write(json.dumps(row, allow_nan=False) + "\n")
            manifest.flush()
            frame_rows.append(row)

    _write_configuration_csv(config_dir / "frames.csv", frame_rows)
    return analyze_configuration(
        config_dir,
        frame_rows,
        config,
        fixed_delta_seconds,
        target_center_local,
        preflight,
    )


def _cleanup_owned_actors(
    sensor_actors: Sequence[Any],
    actors_to_destroy: Sequence[Any],
) -> tuple[list[str], bool]:
    """Attempt every stop/destroy action; never touch actors not supplied here."""
    errors: list[str] = []
    interrupted = False

    for sensor in sensor_actors:
        try:
            sensor.stop()
        except KeyboardInterrupt:
            interrupted = True
            errors.append("Sensor stop interrupted")
        except Exception as exc:
            errors.append(f"Sensor stop failed: {type(exc).__name__}: {exc}")
    for actor in reversed(list(actors_to_destroy)):
        try:
            destroyed = actor.destroy()
            if destroyed is False:
                errors.append(f"Actor {getattr(actor, 'id', 'unknown')} destroy returned False")
        except KeyboardInterrupt:
            interrupted = True
            errors.append("Actor destroy interrupted")
        except Exception as exc:
            errors.append(f"Actor destroy failed: {type(exc).__name__}: {exc}")
    return errors, interrupted


def analyze_configuration(
    config_dir: Path,
    frame_rows: Sequence[Mapping[str, Any]],
    config: DiagnosticConfig,
    fixed_delta_seconds: float,
    target_center_local: FloatArray,
    preflight: Mapping[str, Any],
) -> dict[str, Any]:
    """Produce per-frame temporal comparisons from already-saved raw data."""
    intrinsics = camera_intrinsics(
        config.width,
        config.height,
        config.fov_degrees,
        config.principal_point_convention,
    )
    rgb_frames: list[NDArray[np.uint8]] = []
    masks: list[NDArray[np.bool_]] = []
    flow_summaries: list[dict[str, Any]] = []
    geometric_displacements: list[dict[str, Any] | None] = [None]
    commanded_displacements: list[dict[str, Any] | None] = [None]
    rgb_displacements: list[dict[str, Any] | None] = [None]
    verified_mask = np.load(
        config_dir / str(preflight["verified_visible_mask_file"]),
        allow_pickle=False,
    ).astype(bool)
    verified_reference_polygon = np.load(
        config_dir / str(preflight["verified_reference_polygon_file"]),
        allow_pickle=False,
    ).astype(np.float32)
    for index, row in enumerate(frame_rows):
        rgb_path = config_dir / str(row["files"]["rgb_png"])
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape[:2] != (config.height, config.width):
            raise DiagnosticError(f"Could not reload saved RGB frame: {rgb_path}")
        rgb_frames.append(rgb)

        target_matrix = np.asarray(row["target_to_world_matrix"], dtype=np.float64)
        camera_matrix = np.asarray(
            row["camera_to_world_matrices"]["rgb"],
            dtype=np.float64,
        )
        polygon, all_in_front = _project_world_polygon(
            np.asarray(row["target_plane_corners_local"], dtype=np.float64),
            target_matrix,
            camera_matrix,
            intrinsics,
        )
        if not all_in_front:
            masks.append(np.zeros((config.height, config.width), dtype=bool))
        else:
            masks.append(
                warp_verified_visible_mask(
                    verified_mask,
                    verified_reference_polygon,
                    polygon,
                    config.width,
                    config.height,
                    config.target_interior_margin_px,
                )
            )

        raw_path = config_dir / str(row["files"]["optical_flow_float32_raw"])
        flow = decode_optical_flow(raw_path.read_bytes(), config.width, config.height)
        flow_summaries.append(_flow_summary(flow, masks[-1]))

        if index:
            previous = frame_rows[index - 1]
            displacement, valid = target_center_displacement_px(
                target_center_local,
                np.asarray(previous["target_to_world_matrix"], dtype=np.float64),
                target_matrix,
                np.asarray(
                    previous["camera_to_world_matrices"]["rgb"],
                    dtype=np.float64,
                ),
                camera_matrix,
                intrinsics,
            )
            geometric_displacements.append(
                {"valid": valid, "displacement_px": displacement.tolist() if valid else None}
            )
            offset_delta = float(
                row["target_lateral_offset_command_m"]
                - previous["target_lateral_offset_command_m"]
            )
            command_displacement, command_valid = _commanded_displacement_px(
                target_center_local,
                np.asarray(previous["target_to_world_matrix"], dtype=np.float64),
                np.asarray(
                    previous["camera_to_world_matrices"]["rgb"],
                    dtype=np.float64,
                ),
                camera_matrix,
                intrinsics,
                offset_delta,
            )
            commanded_displacements.append(
                {
                    "valid": command_valid,
                    "displacement_px": (
                        command_displacement.tolist() if command_valid else None
                    ),
                }
            )
            rgb_result = track_rgb_landmarks(
                rgb_frames[index - 1],
                rgb_frames[index],
                masks[index - 1],
                masks[index],
                config.minimum_landmarks,
            )
            rgb_displacements.append(rgb_result)

    comparison_rows: list[dict[str, Any]] = []
    for index, row in enumerate(frame_rows):
        summary = flow_summaries[index]
        scaled_flow = summary.get("median_scaled_components_unassigned_units")
        if not summary.get("valid") or scaled_flow is None:
            comparison_rows.append(
                {
                    "flow_frame_id": row["frame_id"],
                    "phase": row["phase"],
                    "flow_valid": False,
                    "reason": summary.get("reason"),
                    "candidate_previous_to_current": None,
                    "candidate_current_to_next": None,
                }
            )
            continue
        previous_pair = _interval_comparison(
            index - 1,
            index,
            frame_rows,
            geometric_displacements,
            rgb_displacements,
            commanded_displacements,
            scaled_flow,
            fixed_delta_seconds,
        )
        next_pair = _interval_comparison(
            index,
            index + 1,
            frame_rows,
            geometric_displacements,
            rgb_displacements,
            commanded_displacements,
            scaled_flow,
            fixed_delta_seconds,
        )
        comparison_rows.append(
            {
                "flow_frame_id": row["frame_id"],
                "phase": row["phase"],
                "flow_valid": True,
                "interior_pixel_count": summary["pixel_count"],
                "median_raw_xy": summary["median_raw_xy"],
                "median_scaled_components_unassigned_units": scaled_flow,
                "median_scaled_magnitude_unassigned_units": summary[
                    "median_scaled_magnitude_unassigned_units"
                ],
                "candidate_previous_to_current": previous_pair,
                "candidate_current_to_next": next_pair,
            }
        )

    analysis = _summarize_configuration(
        str(config_dir.name),
        fixed_delta_seconds,
        frame_rows,
        flow_summaries,
        comparison_rows,
        preflight,
        config,
        config.classification_relative_error_tolerance,
    )
    analysis["status"] = "COMPLETE"
    analysis["preflight"] = preflight
    analysis["flow_frame_comparisons"] = comparison_rows
    analysis_path = config_dir / "analysis" / "analysis.json"
    _atomic_json(analysis_path, analysis)
    _write_comparison_csv(config_dir / "analysis" / "comparisons.csv", comparison_rows)
    return analysis


def _interval_comparison(
    start_index: int,
    end_index: int,
    frame_rows: Sequence[Mapping[str, Any]],
    geometric_displacements: Sequence[dict[str, Any] | None],
    rgb_displacements: Sequence[dict[str, Any] | None],
    commanded_displacements: Sequence[dict[str, Any] | None],
    flow_scaled_components: Sequence[float],
    fixed_delta_seconds: float,
) -> dict[str, Any] | None:
    if start_index < 0 or end_index >= len(frame_rows) or end_index != start_index + 1:
        return None
    geometry = geometric_displacements[end_index]
    rgb = rgb_displacements[end_index]
    geometry_vector = (
        geometry["displacement_px"]
        if geometry is not None and geometry.get("valid")
        else None
    )
    rgb_vector = (
        rgb["median_displacement_px"]
        if rgb is not None and rgb.get("valid")
        else None
    )
    command = commanded_displacements[end_index]
    command_vector = (
        command["displacement_px"]
        if command is not None and command.get("valid")
        else None
    )
    return {
        "start_frame_id": frame_rows[start_index]["frame_id"],
        "end_frame_id": frame_rows[end_index]["frame_id"],
        "geometric_reference": compare_vectors(
            flow_scaled_components,
            geometry_vector,
            fixed_delta_seconds,
        ),
        "rgb_landmark_reference": compare_vectors(
            flow_scaled_components,
            rgb_vector,
            fixed_delta_seconds,
        ),
        "commanded_reference_displacement_px": command_vector,
        "rgb_landmark_count": None if rgb is None else rgb.get("landmark_count"),
        "rgb_source_landmark_count": (
            None if rgb is None else rgb.get("source_landmark_count")
        ),
        "rgb_tracking_success_ratio": (
            None if rgb is None else rgb.get("tracking_success_ratio")
        ),
        "rgb_valid": bool(rgb is not None and rgb.get("valid")),
    }


def _summarize_configuration(
    label: str,
    fixed_delta_seconds: float,
    frame_rows: Sequence[Mapping[str, Any]],
    flow_summaries: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
    preflight: Mapping[str, Any],
    config: DiagnosticConfig,
    relative_error_tolerance: float,
) -> dict[str, Any]:
    motion_indices = [
        index
        for index, row in enumerate(frame_rows)
        if row["phase"] in ("move_positive", "move_reverse")
        and flow_summaries[index].get("valid")
    ]
    flow_magnitudes = [
        float(flow_summaries[index]["median_scaled_magnitude_unassigned_units"])
        for index in motion_indices
    ]
    geometric_magnitudes: list[float] = []
    for index in motion_indices:
        candidate = comparison_rows[index].get("candidate_previous_to_current")
        if candidate is None:
            continue
        vector = candidate["geometric_reference"].get("reference_displacement_px")
        if vector is not None:
            geometric_magnitudes.append(float(np.linalg.norm(vector)))

    first_flow = flow_summaries[0] if flow_summaries else {}
    first_motion_index = next(
        (
            index
            for index, row in enumerate(frame_rows)
            if row["phase"] in ("move_positive", "move_reverse")
        ),
        None,
    )
    interval_evidence: dict[str, dict[str, Any]] = {}
    for interval_name in (
        "candidate_previous_to_current",
        "candidate_current_to_next",
    ):
        steady_samples: list[dict[str, Any]] = []
        for index, row in enumerate(frame_rows):
            phase = str(row["phase"])
            if phase not in ("move_positive", "move_reverse"):
                continue
            start_index = index - 1 if interval_name == "candidate_previous_to_current" else index
            end_index = start_index + 1
            if start_index < 0 or end_index >= len(frame_rows):
                continue
            if (
                frame_rows[start_index]["phase"] != phase
                or frame_rows[end_index]["phase"] != phase
                or not flow_summaries[index].get("valid")
            ):
                continue
            comparison = comparison_rows[index].get(interval_name)
            if comparison is None:
                continue
            rgb_reference = comparison["rgb_landmark_reference"]
            geometry_reference = comparison["geometric_reference"]
            steady_samples.append(
                {
                    "flow_frame_id": row["frame_id"],
                    "phase": phase,
                    "flow_magnitude_unassigned_units": flow_summaries[index][
                        "median_scaled_magnitude_unassigned_units"
                    ],
                    "rgb_valid": comparison["rgb_valid"],
                    "rgb_landmark_count": comparison["rgb_landmark_count"],
                    "rgb_tracking_success_ratio": comparison[
                        "rgb_tracking_success_ratio"
                    ],
                    "rgb_displacement_px": rgb_reference.get(
                        "reference_displacement_px"
                    ),
                    "geometric_displacement_px": geometry_reference.get(
                        "reference_displacement_px"
                    ),
                    "commanded_displacement_px": comparison[
                        "commanded_reference_displacement_px"
                    ],
                    "rgb_geometry_direction_cosine": _vector_consistency(
                        rgb_reference.get("reference_displacement_px"),
                        geometry_reference.get("reference_displacement_px"),
                        config.rgb_displacement_relative_tolerance,
                        config.rgb_displacement_absolute_tolerance_px,
                        config.minimum_rgb_direction_cosine,
                    )["direction_cosine"],
                }
            )
        interval_evidence[interval_name] = {
            "steady_motion_samples": steady_samples,
            "candidate_interval": interval_name,
        }

    return {
        "configuration": label,
        "fixed_delta_seconds": fixed_delta_seconds,
        "sensor_tick_seconds": SENSOR_TICK_EVERY_SIMULATION_STEP,
        "frame_count": len(frame_rows),
        "first_measurement": {
            "frame_id": None if not frame_rows else frame_rows[0]["frame_id"],
            "phase": None if not frame_rows else frame_rows[0]["phase"],
            "flow_summary": first_flow,
            "note": "Recorded as received; no first-frame discard or correction.",
        },
        "first_motion_measurement": (
            None
            if first_motion_index is None
            else {
                "frame_id": frame_rows[first_motion_index]["frame_id"],
                "phase": frame_rows[first_motion_index]["phase"],
                "flow_summary": flow_summaries[first_motion_index],
            }
        ),
        "steady_motion_summary": {
            "usable_flow_frame_count": len(flow_magnitudes),
            "median_flow_scaled_magnitude_unassigned_units": (
                float(np.median(flow_magnitudes)) if flow_magnitudes else None
            ),
            "median_geometric_displacement_px": (
                float(np.median(geometric_magnitudes)) if geometric_magnitudes else None
            ),
            "relative_error_tolerance_for_classification": relative_error_tolerance,
        },
        "interval_direction_summary": _interval_direction_summary(comparison_rows),
        "preflight": dict(preflight),
        "interval_evidence": interval_evidence,
    }


def _interval_direction_summary(
    comparison_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for interval_name in (
        "candidate_previous_to_current",
        "candidate_current_to_next",
    ):
        cosines: list[float] = []
        for row in comparison_rows:
            candidate = row.get(interval_name)
            if candidate is None:
                continue
            cosine = candidate["geometric_reference"].get("direction_cosine")
            if cosine is not None and row["phase"] in ("move_positive", "move_reverse"):
                cosines.append(float(cosine))
        if cosines:
            median_cosine = float(np.median(cosines))
            direction = (
                "same_direction"
                if median_cosine >= 0.8
                else "opposite_direction"
                if median_cosine <= -0.8
                else "mixed_or_unaligned"
            )
        else:
            median_cosine = None
            direction = "insufficient_valid_comparisons"
        results[interval_name] = {
            "median_direction_cosine": median_cosine,
            "direction_result": direction,
            "comparison_count": len(cosines),
        }
    return results


def _write_comparison_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "flow_frame_id",
        "phase",
        "flow_valid",
        "interior_pixel_count",
        "median_raw_xy",
        "median_scaled_components_unassigned_units",
        "candidate_previous_to_current",
        "candidate_current_to_next",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            for key in ("median_raw_xy", "median_scaled_components_unassigned_units"):
                if key in output:
                    output[key] = json.dumps(output[key], allow_nan=False)
            for key in ("candidate_previous_to_current", "candidate_current_to_next"):
                output[key] = json.dumps(output.get(key), allow_nan=False)
            writer.writerow(output)


def _prepare_settings(world: Any, fixed_delta_seconds: float) -> None:
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = fixed_delta_seconds
    if bool(getattr(settings, "substepping", False)):
        maximum_step = float(settings.max_substep_delta_time)
        if maximum_step <= 0.0:
            raise DiagnosticError("World max_substep_delta_time must be positive")
        settings.max_substeps = max(
            int(settings.max_substeps),
            math.ceil(fixed_delta_seconds / maximum_step),
        )
    world.apply_settings(settings)


def _weather_to_dict(weather: Any) -> dict[str, float]:
    names = (
        "cloudiness",
        "precipitation",
        "precipitation_deposits",
        "wind_intensity",
        "sun_azimuth_angle",
        "sun_altitude_angle",
        "fog_density",
        "fog_distance",
        "wetness",
    )
    return {
        name: float(getattr(weather, name))
        for name in names
        if hasattr(weather, name)
    }


def collect_diagnostic(config: DiagnosticConfig) -> dict[str, Any]:
    """Run both configured timesteps; this function is never called on import."""
    validate_config(config)
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = config.output_dir or (
        DEFAULT_RUN_ROOT / f"optical_flow_temporal_{timestamp_tag}"
    )
    directories = _prepare_run_directory(output_dir.resolve())
    report: dict[str, Any] = {
        "status": "INCOMPLETE",
        "execution_state": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "carla_version_required": REQUIRED_CARLA_VERSION,
        "map_required": REQUIRED_MAP,
        "configurations": {},
        "errors": [],
        "cleanup_errors": [],
        "limitations": [
            "Temporal units and vector interval are experimental hypotheses, not assumed conversions.",
            "The advertisement target plane is assumed to be the local Y-Z face with local +X toward the camera.",
            "CARLA's first-frame velocity-buffer initialization is not specified by this diagnostic.",
        ],
    }
    _atomic_json(directories["metadata"] / "experiment_report.json", report)
    _atomic_json(
        directories["metadata"] / "diagnostic_config.json",
        {
            **asdict(config),
            "output_dir": str(output_dir.resolve()),
            "time_steps_seconds": list(TIME_STEPS_SECONDS),
            "physical_target_speed_mps": config.target_speed_mps,
            "target_translation_per_capture_m": {
                f"{delta:g}": config.target_speed_mps * delta
                for delta in TIME_STEPS_SECONDS
            },
            "depth_model": "not used; target geometry and transforms define projection",
            "principal_point_convention": config.principal_point_convention,
            "synchronization_policy": {
                "pairing": "exact callback frame ID and timestamp against world snapshot",
                "max_callback_flush_ticks": MAX_CALLBACK_FLUSH_TICKS,
                "max_callback_flush_wait_seconds": MAX_CALLBACK_FLUSH_WAIT_SECONDS,
                "raw_callback_archive": "config_<label>/callback_raw/<sensor>/",
                "do_not_substitute_neighboring_frames": True,
            },
        },
    )

    owned_actors: list[Any] = []
    world: Any | None = None
    original_settings: Any | None = None
    original_weather: Any | None = None
    interrupted = False
    try:
        try:
            import carla
        except ImportError as exc:
            raise DiagnosticError("CARLA Python API is not installed in this interpreter") from exc
        client = carla.Client(config.host, config.port)
        client.set_timeout(config.connection_timeout_seconds)
        client_version = str(client.get_client_version())
        server_version = str(client.get_server_version())
        if client_version.split("-")[0].split("+")[0] != REQUIRED_CARLA_VERSION:
            raise DiagnosticError(f"Client version {client_version}; required {REQUIRED_CARLA_VERSION}")
        if server_version.split("-")[0].split("+")[0] != REQUIRED_CARLA_VERSION:
            raise DiagnosticError(f"Server version {server_version}; required {REQUIRED_CARLA_VERSION}")
        world = client.get_world()
        map_name = str(world.get_map().name).rstrip("/").split("/")[-1]
        if map_name != REQUIRED_MAP:
            raise DiagnosticError(f"Active map is {map_name!r}; required {REQUIRED_MAP!r}")
        report["environment"] = {
            "client_version": client_version,
            "server_version": server_version,
            "map_name": map_name,
            "python_version": sys.version,
        }
        _atomic_json(directories["metadata"] / "experiment_report.json", report)

        library = world.get_blueprint_library()
        blueprints = {}
        for blueprint_id in (
            VEHICLE_BLUEPRINT,
            config.target_blueprint,
            RGB_BLUEPRINT,
            FLOW_BLUEPRINT,
        ):
            if not library.filter(blueprint_id):
                raise DiagnosticError(f"Required blueprint is unavailable: {blueprint_id}")
            blueprints[blueprint_id] = library.find(blueprint_id)

        original_settings = world.get_settings()
        original_weather = world.get_weather()
        _prepare_settings(world, TIME_STEPS_SECONDS[0])
        report["original_world_settings"] = {
            "synchronous_mode": bool(original_settings.synchronous_mode),
            "fixed_delta_seconds": original_settings.fixed_delta_seconds,
            "substepping": bool(getattr(original_settings, "substepping", False)),
            "max_substep_delta_time": getattr(original_settings, "max_substep_delta_time", None),
            "max_substeps": getattr(original_settings, "max_substeps", None),
        }
        report["original_weather"] = _weather_to_dict(original_weather)

        vehicle_blueprint = blueprints[VEHICLE_BLUEPRINT]
        vehicle_blueprint.set_attribute("role_name", "ghostdriver_temporal_diagnostic")
        vehicle = None
        for spawn_point in world.get_map().get_spawn_points():
            vehicle = world.try_spawn_actor(vehicle_blueprint, spawn_point)
            if vehicle is not None:
                owned_actors.append(vehicle)
                break
        if vehicle is None:
            raise DiagnosticError("Could not spawn the diagnostic camera rig")
        vehicle.set_autopilot(False)
        vehicle.apply_control(
            carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0, hand_brake=True)
        )
        vehicle.set_simulate_physics(False)

        config_summaries = []
        for index, fixed_delta in enumerate(TIME_STEPS_SECONDS):
            label = "A" if index == 0 else "B"
            _prepare_settings(world, fixed_delta)
            target_blueprint = blueprints[config.target_blueprint]
            if target_blueprint.has_attribute("role_name"):
                target_blueprint.set_attribute(
                    "role_name",
                    "ghostdriver_temporal_target",
                )
            vehicle_transform = vehicle.get_transform()
            camera_mount_transform = carla.Transform(
                carla.Location(
                    x=CAMERA_MOUNT["x"],
                    y=CAMERA_MOUNT["y"],
                    z=CAMERA_MOUNT["z"],
                ),
                carla.Rotation(),
            )
            target_location = vehicle_transform.transform(
                carla.Location(
                    x=CAMERA_MOUNT["x"] + config.target_distance_m,
                    y=0.0,
                    z=CAMERA_MOUNT["z"],
                )
            )
            target_rotation = carla.Rotation(
                pitch=0.0,
                yaw=float(vehicle_transform.rotation.yaw) + 180.0,
                roll=0.0,
            )
            target = world.try_spawn_actor(
                target_blueprint,
                carla.Transform(target_location, target_rotation),
            )
            if target is None:
                raise DiagnosticError("Target prop spawn failed; no actor was adopted")
            owned_actors.append(target)
            target.set_simulate_physics(False)
            corners_local, center_local, front_x = _target_local_geometry(target)
            adjusted_location = vehicle_transform.transform(
                carla.Location(
                    x=CAMERA_MOUNT["x"] + config.target_distance_m + front_x,
                    y=0.0,
                    z=CAMERA_MOUNT["z"],
                )
            )
            target.set_transform(carla.Transform(adjusted_location, target_rotation))
            target_corners_local, target_center_local, front_x = _target_local_geometry(target)
            # Keep each configuration independent, including renderer history.
            config_owned = [target]
            try:
                config_summaries.append(
                    _collect_configuration(
                        world,
                        carla,
                        vehicle,
                        target,
                        camera_mount_transform,
                        target_corners_local,
                        target_center_local,
                        front_x,
                        config,
                        directories,
                        label,
                        fixed_delta,
                        config_owned,
                        preflight_only=config.preflight_only,
                    )
                )
                report["configurations"][label] = {
                    "status": (
                        "INVALID"
                        if not config_summaries[-1]["preflight"]["passed"]
                        else "PREFLIGHT_PASSED"
                        if config.preflight_only
                        else "COMPLETE"
                    ),
                    "fixed_delta_seconds": fixed_delta,
                    "sensor_tick_seconds": SENSOR_TICK_EVERY_SIMULATION_STEP,
                    "preflight_status": config_summaries[-1]["preflight"]["status"],
                    "analysis_file": f"config_{label}/analysis/analysis.json",
                }
                _atomic_json(
                    directories["metadata"] / "experiment_report.json",
                    report,
                )
            except KeyboardInterrupt:
                interrupted = True
                report["configurations"][label] = {
                    "status": "INTERRUPTED",
                    "fixed_delta_seconds": fixed_delta,
                }
                raise
            except Exception as exc:
                report["configurations"][label] = {
                    "status": "INCOMPLETE",
                    "fixed_delta_seconds": fixed_delta,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                raise
            finally:
                config_cleanup_errors, config_interrupted = _cleanup_owned_actors(
                    [actor for actor in config_owned if actor.type_id.startswith("sensor.")],
                    config_owned,
                )
                for actor in config_owned:
                    if actor in owned_actors:
                        owned_actors.remove(actor)
                report["cleanup_errors"].extend(config_cleanup_errors)
                interrupted = interrupted or config_interrupted
                if config_cleanup_errors or config_interrupted:
                    raise DiagnosticError(
                        f"Configuration {label} cleanup failed: "
                        f"{config_cleanup_errors or 'interrupted'}"
                    )

        report["temporal_basis_assessment"] = (
            {
                "label": "UNRESOLVED",
                "reason": "Preflight-only mode does not collect steady-motion evidence",
            }
            if config.preflight_only
            else classify_temporal_basis(
                config_summaries,
                config.classification_relative_error_tolerance,
                minimum_landmarks=config.minimum_preflight_landmarks,
                minimum_tracking_success_ratio=config.minimum_landmark_tracking_success_ratio,
                minimum_steady_motion_samples=config.minimum_steady_motion_samples,
                rgb_displacement_relative_tolerance=config.rgb_displacement_relative_tolerance,
                rgb_displacement_absolute_tolerance_px=config.rgb_displacement_absolute_tolerance_px,
                minimum_rgb_direction_cosine=config.minimum_rgb_direction_cosine,
            )
        )
        report["configuration_summaries"] = config_summaries
        report["status"] = (
            "INVALID"
            if any(
                not summary.get("preflight", {}).get("passed", False)
                for summary in config_summaries
            )
            else "PREFLIGHT_COMPLETE"
            if config.preflight_only
            else "COMPLETE"
        )
    except KeyboardInterrupt:
        interrupted = True
        report["errors"].append("KeyboardInterrupt received; diagnostic interrupted")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        sensor_actors = [
            actor for actor in owned_actors if str(getattr(actor, "type_id", "")).startswith("sensor.")
        ]
        cleanup_errors, cleanup_interrupted = _cleanup_owned_actors(
            sensor_actors,
            owned_actors,
        )
        report["cleanup_errors"].extend(cleanup_errors)
        interrupted = interrupted or cleanup_interrupted
        if interrupted:
            report["status"] = "INTERRUPTED"
            report["execution_state"] = "INTERRUPTED"
        elif cleanup_errors:
            report["status"] = "FAILED"
            report["execution_state"] = "FINISHED_WITH_ERRORS"
            report["errors"].extend(cleanup_errors)
        elif report["status"] not in ("COMPLETE", "INVALID", "PREFLIGHT_COMPLETE"):
            report["status"] = "INCOMPLETE" if report["configurations"] else "FAILED"
            report["execution_state"] = "FINISHED"
        else:
            report["execution_state"] = "FINISHED"

        if world is not None and original_settings is not None:
            try:
                world.apply_settings(original_settings)
            except KeyboardInterrupt:
                interrupted = True
                report["cleanup_errors"].append("World settings restoration interrupted")
            except Exception as exc:
                report["cleanup_errors"].append(
                    f"World settings restoration failed: {type(exc).__name__}: {exc}"
                )
        if world is not None and original_weather is not None:
            try:
                world.set_weather(original_weather)
            except KeyboardInterrupt:
                interrupted = True
                report["cleanup_errors"].append("Weather restoration interrupted")
            except Exception as exc:
                report["cleanup_errors"].append(
                    f"Weather restoration failed: {type(exc).__name__}: {exc}"
                )
        if report["cleanup_errors"]:
            report["status"] = "INTERRUPTED" if interrupted else "FAILED"
            report["execution_state"] = (
                "INTERRUPTED" if interrupted else "FINISHED_WITH_ERRORS"
            )
            report["errors"].extend(
                error for error in report["cleanup_errors"] if error not in report["errors"]
            )
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            _atomic_json(directories["metadata"] / "experiment_report.json", report)
        except KeyboardInterrupt:
            report["status"] = "INTERRUPTED"
            report["execution_state"] = "INTERRUPTED"
            report["errors"].append("Final report persistence interrupted")
        except Exception as exc:
            report["status"] = "FAILED"
            report["execution_state"] = "FINISHED_WITH_ERRORS"
            report["errors"].append(
                f"Final report persistence failed: {type(exc).__name__}: {exc}"
            )
            print(f"Could not persist final diagnostic report: {exc}", file=sys.stderr)
    return report


def _write_configuration_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a flat, append-only manifest with serialized pose fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "frame_id",
        "timestamp",
        "phase",
        "target_transform",
        "camera_transforms",
        "target_lateral_offset_command_m",
        "fixed_delta_seconds",
        "sensor_tick_seconds",
        "files",
        "raw_byte_counts",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for key in (
                "target_transform",
                "camera_transforms",
                "files",
                "raw_byte_counts",
            ):
                serialized[key] = json.dumps(serialized[key], allow_nan=False)
            writer.writerow(serialized)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-blueprint", default=TARGET_BLUEPRINT)
    parser.add_argument("--target-distance-m", type=float, default=20.0)
    parser.add_argument("--target-speed-mps", type=float, default=2.0)
    parser.add_argument(
        "--max-pending-callback-events",
        type=int,
        default=DEFAULT_MAX_PENDING_CALLBACK_EVENTS,
        help=(
            "Maximum queued callback metadata events per sensor before collection "
            "is marked failed (default: %(default)s)"
        ),
    )
    parser.add_argument("--still-duration-seconds", type=float, default=0.2)
    parser.add_argument("--motion-duration-seconds", type=float, default=0.4)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run both visual preflights and stop before the full motion schedules",
    )
    parser.add_argument(
        "--minimum-target-bbox-area-fraction",
        type=float,
        default=0.005,
    )
    parser.add_argument("--minimum-preflight-landmarks", type=int, default=20)
    parser.add_argument(
        "--minimum-landmark-tracking-success-ratio",
        type=float,
        default=0.6,
    )
    parser.add_argument(
        "--rgb-displacement-relative-tolerance",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--rgb-displacement-absolute-tolerance-px",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--minimum-rgb-direction-cosine",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--minimum-steady-motion-samples",
        type=int,
        default=4,
    )
    args = parser.parse_args(argv)
    config = DiagnosticConfig(
        host=args.host,
        port=args.port,
        output_dir=args.output_dir,
        preflight_only=args.preflight_only,
        target_blueprint=args.target_blueprint,
        target_distance_m=args.target_distance_m,
        target_speed_mps=args.target_speed_mps,
        max_pending_callback_events=args.max_pending_callback_events,
        still_duration_seconds=args.still_duration_seconds,
        motion_duration_seconds=args.motion_duration_seconds,
        minimum_target_bbox_area_fraction=args.minimum_target_bbox_area_fraction,
        minimum_preflight_landmarks=args.minimum_preflight_landmarks,
        minimum_landmark_tracking_success_ratio=(
            args.minimum_landmark_tracking_success_ratio
        ),
        rgb_displacement_relative_tolerance=(
            args.rgb_displacement_relative_tolerance
        ),
        rgb_displacement_absolute_tolerance_px=(
            args.rgb_displacement_absolute_tolerance_px
        ),
        minimum_rgb_direction_cosine=args.minimum_rgb_direction_cosine,
        minimum_steady_motion_samples=args.minimum_steady_motion_samples,
    )
    try:
        validate_config(config)
        report = collect_diagnostic(config)
    except (OSError, TypeError, ValueError) as exc:
        print(f"Diagnostic could not start: {exc}", file=sys.stderr)
        return 2
    print(
        f"Optical-flow temporal diagnostic: {report['status']} "
        f"({len(report['configurations'])}/2 timestep configurations)"
    )
    if report["errors"]:
        print("Error: " + "; ".join(report["errors"]), file=sys.stderr)
    return 0 if report["status"] in ("COMPLETE", "PREFLIGHT_COMPLETE") else 1


if __name__ == "__main__":
    raise SystemExit(main())
