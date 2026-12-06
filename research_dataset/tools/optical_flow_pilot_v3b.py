"""Collect a stationary RGB/depth/optical-flow baseline in CARLA 0.9.16.

Importing this module has no CARLA side effects. Run it explicitly with Python
to connect to CARLA; collection is never started automatically by import.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import numbers
import platform
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from research_dataset.tools.optical_flow_geometry_v3 import (
    decode_carla_depth_bgra,
)


HOST = "127.0.0.1"
PORT = 2000
REQUIRED_CARLA_VERSION = "0.9.16"
REQUIRED_MAP = "Town10HD_Opt"
WIDTH = 1280
HEIGHT = 720
FOV_DEGREES = 90.0
FIXED_DELTA_SECONDS = 0.05
FRAME_COUNT = 100
VEHICLE_BLUEPRINT = "vehicle.tesla.model3"
SENSOR_BLUEPRINTS = {
    "rgb": "sensor.camera.rgb",
    "depth": "sensor.camera.depth",
    "optical_flow": "sensor.camera.optical_flow",
}
SENSOR_MOUNT = {"x": 1.5, "y": 0.0, "z": 1.4, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}
FLOW_COMPONENT_LIMIT = 2.0
CALLBACK_DIAGNOSTIC_HISTORY_LIMIT = 20
CALLBACK_QUEUE_DIAGNOSTIC_LIMIT = 100
SENSOR_FRAME_TRACE_MAX_EVENTS = 512
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "optical_flow_pilot_v3b"
)

FlowArray = NDArray[np.float32]


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated options for the fixed Pilot v3B stationary baseline."""

    host: str = HOST
    port: int = PORT
    timeout_seconds: float = 10.0
    output_dir: Path = DEFAULT_OUTPUT_DIR
    frame_count: int = FRAME_COUNT
    stationary_speed_threshold_mps: float = 0.1
    stationary_consecutive_frames: int = 10
    stationary_timeout_seconds: float = 60.0
    sensor_timeout_seconds: float = 20.0
    max_sensor_lag_frames: int = 8
    timestamp_tolerance_seconds: float = 1e-6
    interval_tolerance_seconds: float = 1e-3
    flow_thresholds: tuple[float, ...] = (0.01, 0.05, 0.1)
    visualization_stride: int = 10


class FrameSynchronizationError(RuntimeError):
    """Raised when sensor measurements do not identify the same frame/time."""


def _validated_frame_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"frame ID must be an integer, got {value!r}")
    frame_id = int(value)
    if frame_id < 0:
        raise ValueError(f"frame ID must be non-negative, got {frame_id}")
    return frame_id


def _call_carla(
    stage: str,
    action: Callable[[], Any],
    set_current_carla_call: Callable[[str | None], None] | None = None,
) -> Any:
    """Run one CARLA operation while retaining its stage only on failure."""
    if set_current_carla_call is not None:
        set_current_carla_call(stage)
    result = action()
    if set_current_carla_call is not None:
        set_current_carla_call(None)
    return result


def _measurement_frame_id_or_none(measurement: Any) -> int | None:
    try:
        return _validated_frame_id(measurement.frame)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


class SensorCallbackDiagnostics:
    """Thread-safe callback counters with bounded recent frame-ID history."""

    def __init__(
        self,
        sensor_names: Sequence[str],
        history_limit: int = CALLBACK_DIAGNOSTIC_HISTORY_LIMIT,
    ) -> None:
        if history_limit < 1:
            raise ValueError("Callback diagnostic history limit must be positive")
        self._lock = threading.Lock()
        self._counts = {name: 0 for name in sensor_names}
        self._recent_frame_ids = {
            name: deque(maxlen=history_limit) for name in sensor_names
        }

    def record(self, sensor_name: str, measurement: Any) -> None:
        frame_id = _measurement_frame_id_or_none(measurement)
        with self._lock:
            self._counts[sensor_name] += 1
            self._recent_frame_ids[sensor_name].append(frame_id)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                sensor_name: {
                    "callback_count": self._counts[sensor_name],
                    "recent_measurement_frame_ids": list(
                        self._recent_frame_ids[sensor_name]
                    ),
                }
                for sensor_name in self._counts
            }


class SensorFrameTrace:
    """Keep a bounded rolling trace of recent sensor and world events."""

    def __init__(
        self,
        event_limit: int = SENSOR_FRAME_TRACE_MAX_EVENTS,
    ) -> None:
        if event_limit < 1:
            raise ValueError("Sensor frame trace event limit must be positive")
        self._event_limit = event_limit
        self._lock = threading.Lock()
        self._first_frame_id: int | None = None
        self._last_frame_id: int | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=event_limit)
        self._event_count = 0

    def configure(self, first_frame_id: int) -> None:
        first_frame = _validated_frame_id(first_frame_id)
        with self._lock:
            self._first_frame_id = first_frame
            self._last_frame_id = None

    def record(
        self,
        sensor_name: str,
        frame_id: int | None,
        event: str,
        expected_frame_id: int | None = None,
        simulation_timestamp: float | None = None,
        tick_frame_id: int | None = None,
    ) -> None:
        if simulation_timestamp is not None:
            try:
                simulation_timestamp = float(simulation_timestamp)
            except (TypeError, ValueError, OverflowError):
                simulation_timestamp = None
            if simulation_timestamp is not None and not math.isfinite(
                simulation_timestamp
            ):
                simulation_timestamp = None
        with self._lock:
            trace_event: dict[str, Any] = {
                "sensor": sensor_name,
                "frame_id": frame_id,
                "event": event,
                "simulation_timestamp": simulation_timestamp,
                "monotonic_timestamp": time.monotonic(),
            }
            if expected_frame_id is not None:
                trace_event["expected_frame_id"] = expected_frame_id
            if tick_frame_id is not None:
                trace_event["tick_frame_id"] = tick_frame_id
            self._events.append(trace_event)
            self._event_count += 1
            if frame_id is not None and (
                self._last_frame_id is None or frame_id > self._last_frame_id
            ):
                self._last_frame_id = frame_id

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "first_frame_id": self._first_frame_id,
                "last_frame_id": self._last_frame_id,
                "event_limit": self._event_limit,
                "event_count": self._event_count,
                "dropped_event_count": max(0, self._event_count - self._event_limit),
                "events": list(self._events),
            }


def _measurement_timestamp_or_none(measurement: Any) -> float | None:
    try:
        timestamp = float(measurement.timestamp)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return timestamp if math.isfinite(timestamp) else None


def _sensor_queue_callback(
    sensor_name: str,
    sensor_queue: queue.Queue[Any],
    diagnostics: SensorCallbackDiagnostics,
    frame_trace: SensorFrameTrace | None = None,
) -> Callable[[Any], None]:
    """Record diagnostics and enqueue the original measurement unchanged."""

    def enqueue(measurement: Any) -> None:
        frame_id = _measurement_frame_id_or_none(measurement)
        simulation_timestamp = _measurement_timestamp_or_none(measurement)
        if frame_trace is not None:
            frame_trace.record(
                sensor_name,
                frame_id,
                "callback_entry",
                simulation_timestamp=simulation_timestamp,
            )
        diagnostics.record(sensor_name, measurement)
        if frame_trace is not None:
            frame_trace.record(
                sensor_name,
                frame_id,
                "before_queue_put",
                simulation_timestamp=simulation_timestamp,
            )
        sensor_queue.put(measurement)
        if frame_trace is not None:
            frame_trace.record(
                sensor_name,
                frame_id,
                "after_queue_put",
                simulation_timestamp=simulation_timestamp,
            )

    return enqueue


def _listen_to_sensor(
    sensor_name: str,
    sensor: Any,
    callback: Callable[[Any], None],
    listener_outcomes: dict[str, dict[str, Any]],
    frame_trace: SensorFrameTrace,
    set_current_carla_call: Callable[[str | None], None] | None = None,
) -> None:
    """Record local listen-call completion; it does not verify server publication."""
    stage = f"sensor[{sensor_name}].listen"
    outcome: dict[str, Any] = {
        "invoked": True,
        "invoked_monotonic_timestamp": time.monotonic(),
        "returned_without_exception": False,
        "raised_exception": None,
    }
    listener_outcomes[sensor_name] = outcome
    frame_trace.record(sensor_name, None, "listen_invoked")
    try:
        _call_carla(
            stage,
            lambda: sensor.listen(callback),
            set_current_carla_call,
        )
    except Exception as exc:
        outcome["completed_monotonic_timestamp"] = time.monotonic()
        outcome["raised_exception"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        frame_trace.record(sensor_name, None, "listen_raised")
        raise

    outcome["completed_monotonic_timestamp"] = time.monotonic()
    outcome["returned_without_exception"] = True
    frame_trace.record(sensor_name, None, "listen_returned")


def _queued_frame_id_snapshot(
    sensor_queue: queue.Queue[Any],
) -> dict[str, Any]:
    """Inspect queued measurements without removing them, with bounded output."""
    with sensor_queue.mutex:
        measurements = tuple(sensor_queue.queue)
    frame_ids = [_measurement_frame_id_or_none(item) for item in measurements]
    return {
        "total_queued": len(frame_ids),
        "frame_ids": frame_ids[:CALLBACK_QUEUE_DIAGNOSTIC_LIMIT],
        "truncated": len(frame_ids) > CALLBACK_QUEUE_DIAGNOSTIC_LIMIT,
    }


def _lag_failure_diagnostics(
    tick_frame: int,
    expected_frame: int,
    lag: int,
    missing_sensors: Sequence[str],
    queues: Mapping[str, queue.Queue[Any]],
    measurement_maps: Mapping[str, Mapping[int, Any]],
) -> dict[str, Any]:
    return {
        "world_tick_frame_id": tick_frame,
        "expected_frame_id": expected_frame,
        "lag_frames": lag,
        "missing_sensors": list(missing_sensors),
        "queued_frame_ids": {
            sensor_name: _queued_frame_id_snapshot(sensor_queue)
            for sensor_name, sensor_queue in queues.items()
        },
        "stored_frame_map_ids": {
            sensor_name: {
                "total_stored": len(measurements),
                "frame_ids": sorted(measurements)[:CALLBACK_QUEUE_DIAGNOSTIC_LIMIT],
                "truncated": len(measurements) > CALLBACK_QUEUE_DIAGNOSTIC_LIMIT,
            }
            for sensor_name, measurements in measurement_maps.items()
        },
    }


def validate_config(config: ExperimentConfig) -> None:
    """Reject invalid configuration before connecting to CARLA."""
    if not config.host.strip():
        raise ValueError("CARLA host must not be empty")
    if not 1 <= config.port <= 65535:
        raise ValueError("CARLA port must be in [1, 65535]")
    if not math.isfinite(config.timeout_seconds) or config.timeout_seconds <= 0:
        raise ValueError("Connection timeout must be finite and positive")
    if config.frame_count != FRAME_COUNT:
        raise ValueError(f"Pilot v3B requires exactly {FRAME_COUNT} frames")
    if (
        not math.isfinite(config.stationary_speed_threshold_mps)
        or config.stationary_speed_threshold_mps < 0
    ):
        raise ValueError("Stationary speed threshold must be finite and non-negative")
    if config.stationary_consecutive_frames < 1:
        raise ValueError("Stationary consecutive frame count must be positive")
    if (
        not math.isfinite(config.stationary_timeout_seconds)
        or config.stationary_timeout_seconds <= 0
    ):
        raise ValueError("Stationary timeout must be finite and positive")
    if not math.isfinite(config.sensor_timeout_seconds) or config.sensor_timeout_seconds <= 0:
        raise ValueError("Sensor timeout must be finite and positive")
    if config.max_sensor_lag_frames < 1:
        raise ValueError("Maximum sensor lag must be at least one frame")
    for label, value in (
        ("timestamp tolerance", config.timestamp_tolerance_seconds),
        ("interval tolerance", config.interval_tolerance_seconds),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} must be finite and non-negative")
    if not config.flow_thresholds:
        raise ValueError("At least one optical-flow threshold is required")
    if any(not math.isfinite(value) or value < 0 for value in config.flow_thresholds):
        raise ValueError("Optical-flow thresholds must be finite and non-negative")
    if config.visualization_stride < 1:
        raise ValueError("Visualization stride must be positive")
    if not isinstance(config.output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")


def decode_optical_flow(raw_data: bytes | bytearray | memoryview, width: int, height: int) -> FlowArray:
    """Decode raw CARLA optical flow as interleaved little-endian float32 (vx, vy).

    The 0.9.16 implementation emits x then y floats per pixel after mapping the
    internal half-float R/G channels with ``(channel - 0.5) * 4``. The raw
    buffer is not BGRA image data. CARLA does not specify the component time
    basis, so this function preserves values without temporal conversion.
    """
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("Flow width and height must be positive integers")
    expected_bytes = width * height * 2 * np.dtype("<f4").itemsize
    if len(raw_data) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} optical-flow bytes, got {len(raw_data)}")
    flow = np.frombuffer(raw_data, dtype="<f4").reshape(height, width, 2).copy()
    if not np.isfinite(flow).all():
        raise ValueError("Optical-flow data contains non-finite values")
    if np.any(np.abs(flow) > FLOW_COMPONENT_LIMIT):
        raise ValueError("Optical-flow component is outside the documented [-2, 2] range")
    return flow


def calculate_flow_metrics(
    flow: NDArray[np.floating[Any]],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    """Summarize raw flow components and vector magnitudes without normalization."""
    array = np.asarray(flow)
    if array.ndim != 3 or array.shape[2] != 2 or array.size == 0:
        raise ValueError("Flow must have non-empty shape [height, width, 2]")
    if not np.isfinite(array).all():
        raise ValueError("Flow metrics require finite values")
    magnitudes = np.hypot(array[:, :, 0], array[:, :, 1])
    total = int(magnitudes.size)
    threshold_percentages: dict[str, float] = {}
    for threshold in thresholds:
        value = float(threshold)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Flow thresholds must be finite and non-negative")
        threshold_percentages[f"{value:g}"] = float(
            100.0 * np.count_nonzero(magnitudes > value) / total
        )
    return {
        "mean_horizontal_flow": float(np.mean(array[:, :, 0])),
        "mean_vertical_flow": float(np.mean(array[:, :, 1])),
        "mean_flow_magnitude": float(np.mean(magnitudes)),
        "median_flow_magnitude": float(np.median(magnitudes)),
        "maximum_flow_magnitude": float(np.max(magnitudes)),
        "flow_magnitude_standard_deviation": float(np.std(magnitudes)),
        "component_standard_deviation_x": float(np.std(array[:, :, 0])),
        "component_standard_deviation_y": float(np.std(array[:, :, 1])),
        "percentage_pixels_above_magnitude_threshold": threshold_percentages,
        "pixel_count": total,
    }


def validate_synchronized_measurements(
    rgb: Any,
    depth: Any,
    optical_flow: Any,
    timestamp_tolerance_seconds: float = 1e-6,
) -> tuple[int, float]:
    """Require matching sensor frame IDs and timestamps; return frame and time."""
    measurements = (rgb, depth, optical_flow)
    try:
        frame_ids = [_validated_frame_id(item.frame) for item in measurements]
        timestamps = [float(item.timestamp) for item in measurements]
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise FrameSynchronizationError(
            f"Sensor measurement lacks a valid frame or timestamp: {exc}"
        ) from exc
    if len(set(frame_ids)) != 1:
        raise FrameSynchronizationError(f"Sensor frame IDs do not match: {frame_ids}")
    if not all(math.isfinite(value) for value in timestamps):
        raise FrameSynchronizationError("Sensor timestamps must be finite")
    if not math.isfinite(timestamp_tolerance_seconds) or timestamp_tolerance_seconds < 0:
        raise ValueError("Timestamp tolerance must be finite and non-negative")
    if max(timestamps) - min(timestamps) > timestamp_tolerance_seconds:
        raise FrameSynchronizationError(
            f"Sensor timestamps differ by {max(timestamps) - min(timestamps):.9g}s "
            f"(tolerance {timestamp_tolerance_seconds:.9g}s)"
        )
    return frame_ids[0], float(sum(timestamps) / len(timestamps))


def _drain_sensor_queues(
    queues: Mapping[str, queue.Queue[Any]],
    measurement_maps: dict[str, dict[int, Any]],
    first_frame: int,
    final_frame: int,
    frame_trace: SensorFrameTrace | None = None,
    trace_frame_id: int | None = None,
) -> None:
    """Move queued measurements without silently dropping unexpected frames."""
    for sensor_name, sensor_queue in queues.items():
        while True:
            if frame_trace is not None:
                frame_trace.record(
                    sensor_name,
                    None,
                    "queue_get_attempt",
                    expected_frame_id=trace_frame_id,
                )
            try:
                measurement = sensor_queue.get_nowait()
            except queue.Empty:
                break
            measurement_frame = _measurement_frame_id_or_none(measurement)
            simulation_timestamp = _measurement_timestamp_or_none(measurement)
            if frame_trace is not None:
                frame_trace.record(
                    sensor_name,
                    measurement_frame,
                    "after_queue_get",
                    simulation_timestamp=simulation_timestamp,
                )
            try:
                measurement_frame = _validated_frame_id(measurement.frame)
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise FrameSynchronizationError(
                    f"{sensor_name} measurement has an invalid frame ID: {exc}"
                ) from exc
            if not first_frame <= measurement_frame <= final_frame:
                raise FrameSynchronizationError(
                    f"Unexpected {sensor_name} measurement frame {measurement_frame}; "
                    f"capture interval is [{first_frame}, {final_frame}]"
                )
            if measurement_frame in measurement_maps[sensor_name]:
                raise FrameSynchronizationError(
                    f"Duplicate {sensor_name} measurement for frame {measurement_frame}"
                )
            measurement_maps[sensor_name][measurement_frame] = measurement
            if frame_trace is not None:
                frame_trace.record(
                    sensor_name,
                    measurement_frame,
                    "after_frame_map_insert",
                    simulation_timestamp=simulation_timestamp,
                )


def _validate_complete_frame_sequence(
    frame_ids: Sequence[int],
    expected_count: int,
) -> None:
    """Require the exact count and contiguous IDs before reporting completion."""
    frame_ids = [_validated_frame_id(frame_id) for frame_id in frame_ids]
    if len(frame_ids) != expected_count:
        raise RuntimeError(
            f"Collected {len(frame_ids)} frames, expected exactly {expected_count}"
        )
    if frame_ids and frame_ids != list(range(frame_ids[0], frame_ids[0] + expected_count)):
        raise RuntimeError("Collected frame IDs are not a contiguous sequence")


def _initial_run_report(frame_count: int) -> dict[str, Any]:
    """Start fail-closed: a crash before finalization leaves an incomplete status."""
    return {
        "status": "INCOMPLETE",
        "execution_state": "RUNNING",
        "requested_frames": frame_count,
        "collected_frames": 0,
        "errors": [],
        "cleanup_errors": [],
    }


def _cleanup_experiment_resources(
    world: Any | None,
    original_settings: Any | None,
    original_weather: Any | None,
    sensor_actors: Mapping[str, Any],
    owned_actors: Sequence[Any],
    set_current_carla_call: Callable[[str | None], None] | None = None,
    failure_observer: Callable[[str, str], None] | None = None,
) -> tuple[list[str], bool]:
    """Stop/destroy owned actors and attempt both world restorations independently."""
    errors: list[str] = []
    interrupted = False

    def attempt(
        label: str,
        stage: str,
        action: Callable[[], Any],
        check_false_result: bool = False,
    ) -> None:
        nonlocal interrupted
        try:
            result = _call_carla(stage, action, set_current_carla_call)
            if check_false_result and result is False:
                raise RuntimeError("CARLA reported actor destruction failure")
        except KeyboardInterrupt:
            interrupted = True
            errors.append(f"{label} interrupted by KeyboardInterrupt")
            if failure_observer is not None:
                failure_observer(stage, "KeyboardInterrupt")
        except Exception as exc:
            errors.append(f"{label} failed: {type(exc).__name__}: {exc}")
            if failure_observer is not None:
                failure_observer(stage, f"{type(exc).__name__}: {exc}")

    for name, actor in sensor_actors.items():
        attempt(
            f"Sensor {name} stop",
            f"sensor[{name}].stop",
            actor.stop,
        )
    for actor in reversed(owned_actors):
        attempt(
            f"Owned actor {getattr(actor, 'id', 'unknown')} destroy",
            f"actor[{getattr(actor, 'id', 'unknown')}].destroy",
            actor.destroy,
            check_false_result=True,
        )
    if world is not None and original_settings is not None:
        attempt(
            "World settings restore",
            "world.apply_settings(original_settings)",
            lambda: world.apply_settings(original_settings),
        )
    if world is not None and original_weather is not None:
        attempt(
            "Weather restore",
            "world.set_weather(original_weather)",
            lambda: world.set_weather(original_weather),
        )
    return errors, interrupted


def _persist_final_outputs(
    directories: Mapping[str, Path],
    report: dict[str, Any],
    metadata_rows: Sequence[Mapping[str, Any]],
    metrics_rows: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float],
) -> None:
    """Persist summaries before the authoritative terminal report, failing closed."""

    def record_failure(label: str, exc: BaseException, was_interrupted: bool) -> None:
        report["status"] = "INTERRUPTED" if was_interrupted else "FAILED"
        report["execution_state"] = "INTERRUPTED" if was_interrupted else "FAILED"
        report["errors"].append(
            f"{label} {'interrupted' if was_interrupted else 'failed'}: "
            f"{type(exc).__name__}: {exc}"
        )

    try:
        _atomic_json(directories["metadata"] / "frames.json", {"frames": metadata_rows})
    except KeyboardInterrupt as exc:
        record_failure("Final frame metadata persistence", exc, was_interrupted=True)
    except Exception as exc:
        record_failure("Final frame metadata persistence", exc, was_interrupted=False)

    if metrics_rows:
        try:
            _write_summary_files(
                directories["reports"],
                metrics_rows,
                thresholds,
            )
        except KeyboardInterrupt as exc:
            record_failure("Summary persistence", exc, was_interrupted=True)
        except Exception as exc:
            record_failure("Summary persistence", exc, was_interrupted=False)

    try:
        _atomic_json(directories["reports"] / "experiment_report.json", report)
    except KeyboardInterrupt as exc:
        record_failure("Final experiment report persistence", exc, was_interrupted=True)
        print("Could not persist final run report: interrupted", file=sys.stderr)
    except Exception as exc:
        record_failure("Final experiment report persistence", exc, was_interrupted=False)
        print(f"Could not persist final run report: {exc}", file=sys.stderr)


def build_frame_metadata(
    frame_id: int,
    timestamp: float,
    files: Mapping[str, str],
    vehicle_transform: Mapping[str, Any],
    camera_transform: Mapping[str, Any],
    vehicle_speed_mps: float,
) -> dict[str, Any]:
    """Build JSON-safe metadata for one fully paired sensor frame."""
    if frame_id < 0 or not math.isfinite(timestamp):
        raise ValueError("Frame ID and timestamp must be valid")
    if not math.isfinite(vehicle_speed_mps) or vehicle_speed_mps < 0:
        raise ValueError("Vehicle speed must be finite and non-negative")
    return {
        "frame_id": int(frame_id),
        "timestamp": float(timestamp),
        "files": dict(files),
        "vehicle_transform": dict(vehicle_transform),
        "camera_transform": dict(camera_transform),
        "vehicle_speed_mps": float(vehicle_speed_mps),
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _prepare_output_directories(output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    subdirs = {
        name: output_dir / name
        for name in ("rgb", "depth", "optical_flow", "metadata", "reports")
    }
    for directory in subdirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    if any(path.is_file() for path in output_dir.rglob("*")):
        raise FileExistsError(
            f"Output contains existing files; refusing to overwrite: {output_dir}"
        )
    return subdirs


def _vector_to_dict(value: Any) -> dict[str, float]:
    return {
        "x": float(value.x),
        "y": float(value.y),
        "z": float(value.z),
    }


def _transform_to_dict(transform: Any) -> dict[str, Any]:
    return {
        "location": _vector_to_dict(transform.location),
        "rotation_degrees": {
            "pitch": float(transform.rotation.pitch),
            "yaw": float(transform.rotation.yaw),
            "roll": float(transform.rotation.roll),
        },
    }


def _speed_mps(
    vehicle: Any,
    set_current_carla_call: Callable[[str | None], None] | None = None,
    stage: str = "vehicle.get_velocity",
) -> float:
    velocity = _call_carla(stage, vehicle.get_velocity, set_current_carla_call)
    return math.sqrt(
        float(velocity.x) ** 2
        + float(velocity.y) ** 2
        + float(velocity.z) ** 2
    )


def _measurement_array(measurement: Any) -> NDArray[np.uint8]:
    _validate_camera_measurement(measurement)
    raw = measurement.raw_data
    expected = WIDTH * HEIGHT * 4
    if len(raw) != expected:
        raise ValueError(
            f"{measurement} expected {expected} BGRA bytes, got {len(raw)}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4).copy()


def _validate_camera_measurement(measurement: Any) -> None:
    actual_width = getattr(measurement, "width", None)
    actual_height = getattr(measurement, "height", None)
    actual_fov = getattr(measurement, "fov", None)
    if actual_width != WIDTH or actual_height != HEIGHT:
        raise ValueError(
            f"Sensor dimensions {actual_width}x{actual_height}; "
            f"expected {WIDTH}x{HEIGHT}"
        )
    if actual_fov is None or not math.isclose(
        float(actual_fov),
        FOV_DEGREES,
        rel_tol=0.0,
        abs_tol=1e-4,
    ):
        raise ValueError(
            f"Sensor FOV {actual_fov!r}; expected {FOV_DEGREES:g} degrees"
        )


def _flow_to_bgr(flow: FlowArray) -> NDArray[np.uint8]:
    """Create a visualization only; the raw flow array is stored separately."""
    magnitude = np.hypot(flow[:, :, 0], flow[:, :, 1])
    angle = np.mod(np.arctan2(flow[:, :, 1], flow[:, :, 0]), 2.0 * np.pi)
    scale = max(float(np.percentile(magnitude, 99)), 1e-8)
    hsv = np.zeros((*magnitude.shape, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.uint8(angle * (179.0 / (2.0 * np.pi)))
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.uint8(np.clip(magnitude / scale, 0.0, 1.0) * 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _write_png(path: Path, image: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write PNG diagnostic: {path}")


def _measurement_transform(measurement: Any) -> dict[str, Any]:
    return _transform_to_dict(measurement.transform)


def _validate_sensor_transforms(
    rgb: Mapping[str, Any],
    depth: Mapping[str, Any],
    optical_flow: Mapping[str, Any],
) -> None:
    transforms = (rgb, depth, optical_flow)
    reference = transforms[0]
    for candidate in transforms[1:]:
        for key in ("location", "rotation_degrees"):
            for axis, ref_value in reference[key].items():
                if not math.isclose(
                    float(ref_value),
                    float(candidate[key][axis]),
                    rel_tol=0.0,
                    abs_tol=1e-5,
                ):
                    raise FrameSynchronizationError(
                        f"Sensor camera transforms differ at {key}.{axis}"
                    )


def _configure_world_settings(
    world: Any,
    set_current_carla_call: Callable[[str | None], None] | None = None,
) -> None:
    settings = _call_carla(
        "world.get_settings(for_configuration)",
        world.get_settings,
        set_current_carla_call,
    )
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
    if bool(getattr(settings, "substepping", False)):
        maximum_step = float(settings.max_substep_delta_time)
        maximum_steps = int(settings.max_substeps)
        if maximum_step <= 0.0:
            raise ValueError("World max_substep_delta_time must be positive")
        required_steps = math.ceil(FIXED_DELTA_SECONDS / maximum_step)
        if maximum_steps < required_steps:
            settings.max_substeps = required_steps
    _call_carla(
        "world.apply_settings(synchronous_capture)",
        lambda: world.apply_settings(settings),
        set_current_carla_call,
    )


def _wait_for_stationary_vehicle(
    world: Any,
    vehicle: Any,
    config: ExperimentConfig,
    set_current_carla_call: Callable[[str | None], None] | None = None,
) -> tuple[int, list[float]]:
    deadline = time.monotonic() + config.stationary_timeout_seconds
    consecutive = 0
    last_frame = -1
    speeds: list[float] = []
    while time.monotonic() < deadline:
        frame_id = int(
            _call_carla(
                "stationary.world.tick",
                lambda: world.tick(config.timeout_seconds),
                set_current_carla_call,
            )
        )
        snapshot = _call_carla(
            "stationary.world.get_snapshot",
            world.get_snapshot,
            set_current_carla_call,
        )
        if int(snapshot.frame) != frame_id:
            raise FrameSynchronizationError(
                f"World tick returned frame {frame_id}, snapshot is {snapshot.frame}"
            )
        speed = _speed_mps(
            vehicle,
            set_current_carla_call,
            "stationary.vehicle.get_velocity",
        )
        if not math.isfinite(speed):
            raise ValueError("Vehicle reported non-finite velocity")
        speeds.append(speed)
        last_frame = frame_id
        consecutive = consecutive + 1 if speed <= config.stationary_speed_threshold_mps else 0
        if consecutive >= config.stationary_consecutive_frames:
            return last_frame, speeds
    raise TimeoutError(
        "Vehicle did not remain below "
        f"{config.stationary_speed_threshold_mps:g} m/s for "
        f"{config.stationary_consecutive_frames} consecutive frames"
    )


def _flow_metric_row(
    frame_id: int,
    timestamp: float,
    flow_metrics: Mapping[str, Any],
    rgb_mean_absolute_difference: float | None,
    depth_mean_absolute_difference_m: float | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "mean_horizontal_flow": flow_metrics["mean_horizontal_flow"],
        "mean_vertical_flow": flow_metrics["mean_vertical_flow"],
        "mean_flow_magnitude": flow_metrics["mean_flow_magnitude"],
        "median_flow_magnitude": flow_metrics["median_flow_magnitude"],
        "maximum_flow_magnitude": flow_metrics["maximum_flow_magnitude"],
        "flow_magnitude_standard_deviation": flow_metrics[
            "flow_magnitude_standard_deviation"
        ],
        "component_standard_deviation_x": flow_metrics["component_standard_deviation_x"],
        "component_standard_deviation_y": flow_metrics["component_standard_deviation_y"],
        "rgb_mean_absolute_difference": rgb_mean_absolute_difference,
        "depth_mean_absolute_difference_m": depth_mean_absolute_difference_m,
    }
    for threshold, percentage in flow_metrics[
        "percentage_pixels_above_magnitude_threshold"
    ].items():
        row[f"percentage_above_magnitude_{threshold}"] = percentage
    return row


def _append_csv_row(path: Path, row: Mapping[str, Any], fieldnames: Sequence[str] | None) -> list[str]:
    names = list(fieldnames) if fieldnames is not None else list(row.keys())
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="raise")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
    return names


def _render_diagnostics(
    directories: Mapping[str, Path],
    frame_id: int,
    flow: FlowArray,
    rgb_difference: NDArray[np.uint8] | None,
    depth_difference_m: NDArray[np.float64] | None,
) -> None:
    diagnostic_dir = directories["reports"] / "visualizations"
    _write_png(
        diagnostic_dir / f"flow_{frame_id:08d}.png",
        _flow_to_bgr(flow),
    )
    if rgb_difference is not None:
        rgb_gray = cv2.cvtColor(rgb_difference, cv2.COLOR_BGR2GRAY)
        rgb_preview = cv2.applyColorMap(
            cv2.normalize(rgb_gray, None, 0, 255, cv2.NORM_MINMAX),
            cv2.COLORMAP_TURBO,
        )
        _write_png(diagnostic_dir / f"rgb_difference_{frame_id:08d}.png", rgb_preview)
    if depth_difference_m is not None:
        finite = np.isfinite(depth_difference_m)
        depth_preview = np.zeros(depth_difference_m.shape, dtype=np.uint8)
        if np.any(finite):
            scale = max(float(np.percentile(depth_difference_m[finite], 99)), 1e-9)
            depth_preview[finite] = np.uint8(
                np.clip(depth_difference_m[finite] / scale, 0.0, 1.0) * 255
            )
        _write_png(
            diagnostic_dir / f"depth_difference_{frame_id:08d}.png",
            cv2.applyColorMap(depth_preview, cv2.COLORMAP_TURBO),
        )


def _jsonable_config(config: ExperimentConfig) -> dict[str, Any]:
    result = asdict(config)
    result["output_dir"] = str(config.output_dir.resolve())
    result["flow_thresholds"] = list(config.flow_thresholds)
    result.update(
        {
            "carla_version_required": REQUIRED_CARLA_VERSION,
            "map_required": REQUIRED_MAP,
            "resolution": [WIDTH, HEIGHT],
            "camera_fov_degrees": FOV_DEGREES,
            "fixed_delta_seconds": FIXED_DELTA_SECONDS,
            "capture_fps": 1.0 / FIXED_DELTA_SECONDS,
            "vehicle_blueprint": VEHICLE_BLUEPRINT,
            "sensor_blueprints": dict(SENSOR_BLUEPRINTS),
            "sensor_mount_relative_to_vehicle": dict(SENSOR_MOUNT),
            "flow_storage_note": (
                "CARLA-converted float32 x/y components saved unchanged; "
                "no additional normalization"
            ),
            "depth_storage_note": "Raw BGRA uint8 channels saved losslessly as NPY",
        }
    )
    return result


def _weather_to_dict(weather: Any) -> dict[str, Any]:
    names = (
        "cloudiness",
        "precipitation",
        "precipitation_deposits",
        "wind_intensity",
        "sun_azimuth_angle",
        "sun_altitude_angle",
        "fog_density",
        "fog_distance",
        "fog_falloff",
        "wetness",
        "scattering_intensity",
        "mie_scattering_scale",
        "rayleigh_scattering_scale",
        "dust_storm",
    )
    return {
        name: float(getattr(weather, name))
        for name in names
        if hasattr(weather, name)
    }


def collect_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Collect exactly 100 synchronized frames; return a complete/failure report."""
    validate_config(config)
    directories = _prepare_output_directories(config.output_dir.resolve())
    config_payload = _jsonable_config(config)
    _atomic_json(directories["metadata"] / "experiment_config.json", config_payload)
    environment: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "connection_attempt": {"host": config.host, "port": config.port},
        "required_carla_version": REQUIRED_CARLA_VERSION,
        "required_map": REQUIRED_MAP,
        "connection_verified": False,
    }
    _atomic_json(directories["metadata"] / "environment.json", environment)

    report = _initial_run_report(config.frame_count)
    report.update(
        {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "limitations": [
                "This is a stationary sensor-noise baseline, not a geometric accuracy validation.",
                "CARLA optical-flow components are preserved as raw x/y floats; their time basis is unresolved.",
                "Depth values are retained in the original encoded BGRA representation; axial/radial interpretation is not selected.",
            ],
        }
    )
    _atomic_json(directories["reports"] / "experiment_report.json", report)

    owned_actors: list[Any] = []
    world: Any | None = None
    original_settings: Any | None = None
    original_weather: Any | None = None
    queues: dict[str, queue.Queue[Any]] = {}
    sensor_actors: dict[str, Any] = {}
    measurement_maps: dict[str, dict[int, Any]] = {}
    snapshot_map: dict[int, dict[str, Any]] = {}
    metadata_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    collection_error: str | None = None
    interrupted = False
    callback_diagnostics = SensorCallbackDiagnostics(tuple(SENSOR_BLUEPRINTS))
    sensor_frame_trace = SensorFrameTrace()
    listener_outcomes: dict[str, dict[str, Any]] = {}
    lag_failure_diagnostics: dict[str, Any] | None = None
    current_carla_call: str | None = None
    cleanup_failure_diagnostics: list[dict[str, str]] = []

    def set_current_carla_call(stage: str | None) -> None:
        nonlocal current_carla_call
        current_carla_call = stage

    def record_cleanup_failure(stage: str, error: str) -> None:
        cleanup_failure_diagnostics.append({"stage": stage, "error": error})

    try:
        try:
            import carla
        except ImportError as exc:
            raise RuntimeError(
                "CARLA Python API is unavailable in this interpreter"
            ) from exc

        client = _call_carla(
            "carla.Client",
            lambda: carla.Client(config.host, config.port),
            set_current_carla_call,
        )
        _call_carla(
            "client.set_timeout",
            lambda: client.set_timeout(config.timeout_seconds),
            set_current_carla_call,
        )
        client_version = str(
            _call_carla(
                "client.get_client_version",
                client.get_client_version,
                set_current_carla_call,
            )
        )
        server_version = str(
            _call_carla(
                "client.get_server_version",
                client.get_server_version,
                set_current_carla_call,
            )
        )
        environment.update(
            {
                "carla_client_version": client_version,
                "carla_server_version": server_version,
            }
        )
        _atomic_json(directories["metadata"] / "environment.json", environment)
        if client_version.split("-")[0].split("+")[0] != REQUIRED_CARLA_VERSION:
            raise RuntimeError(f"CARLA client version is {client_version}, required {REQUIRED_CARLA_VERSION}")
        if server_version.split("-")[0].split("+")[0] != REQUIRED_CARLA_VERSION:
            raise RuntimeError(f"CARLA server version is {server_version}, required {REQUIRED_CARLA_VERSION}")

        world = _call_carla(
            "client.get_world",
            client.get_world,
            set_current_carla_call,
        )
        active_map = _call_carla(
            "world.get_map",
            world.get_map,
            set_current_carla_call,
        )
        map_name = str(active_map.name).rstrip("/").split("/")[-1]
        environment["map_name"] = map_name
        _atomic_json(directories["metadata"] / "environment.json", environment)
        if map_name != REQUIRED_MAP:
            raise RuntimeError(f"Active map is {map_name!r}; required {REQUIRED_MAP!r}")

        library = _call_carla(
            "world.get_blueprint_library",
            world.get_blueprint_library,
            set_current_carla_call,
        )
        required_blueprints = [VEHICLE_BLUEPRINT, *SENSOR_BLUEPRINTS.values()]
        blueprints: dict[str, Any] = {}
        for blueprint_id in required_blueprints:
            matches = _call_carla(
                f"blueprint_library.filter({blueprint_id})",
                lambda blueprint_id=blueprint_id: library.filter(blueprint_id),
                set_current_carla_call,
            )
            if not matches:
                raise RuntimeError(f"Required CARLA blueprint is missing: {blueprint_id}")
            blueprints[blueprint_id] = _call_carla(
                f"blueprint_library.find({blueprint_id})",
                lambda blueprint_id=blueprint_id: library.find(blueprint_id),
                set_current_carla_call,
            )

        original_settings = _call_carla(
            "world.get_settings(original)",
            world.get_settings,
            set_current_carla_call,
        )
        original_weather = _call_carla(
            "world.get_weather(original)",
            world.get_weather,
            set_current_carla_call,
        )
        _configure_world_settings(world, set_current_carla_call)
        environment.update(
            {
                "weather_before_capture": _weather_to_dict(original_weather),
                "world_settings_before_capture": {
                    "synchronous_mode": bool(original_settings.synchronous_mode),
                    "fixed_delta_seconds": original_settings.fixed_delta_seconds,
                    "substepping": bool(getattr(original_settings, "substepping", False)),
                    "max_substep_delta_time": getattr(
                        original_settings, "max_substep_delta_time", None
                    ),
                    "max_substeps": getattr(original_settings, "max_substeps", None),
                },
                "connection_verified": True,
            }
        )
        _atomic_json(directories["metadata"] / "environment.json", environment)

        vehicle_blueprint = blueprints[VEHICLE_BLUEPRINT]
        _call_carla(
            "vehicle_blueprint.set_attribute(role_name)",
            lambda: vehicle_blueprint.set_attribute("role_name", "ghostdriver_v3b"),
            set_current_carla_call,
        )
        vehicle = None
        spawn_map = _call_carla(
            "world.get_map(for_spawn_points)",
            world.get_map,
            set_current_carla_call,
        )
        spawn_points = _call_carla(
            "map.get_spawn_points",
            spawn_map.get_spawn_points,
            set_current_carla_call,
        )
        for spawn_point in spawn_points:
            candidate = _call_carla(
                "world.try_spawn_actor(vehicle)",
                lambda spawn_point=spawn_point: world.try_spawn_actor(
                    vehicle_blueprint,
                    spawn_point,
                ),
                set_current_carla_call,
            )
            if candidate is not None:
                vehicle = candidate
                owned_actors.append(vehicle)
                break
        if vehicle is None:
            raise RuntimeError("Could not spawn Tesla Model 3 at any valid spawn point")
        _call_carla(
            "vehicle.set_autopilot",
            lambda: vehicle.set_autopilot(False),
            set_current_carla_call,
        )
        vehicle_control = carla.VehicleControl(
            throttle=0.0,
            steer=0.0,
            brake=1.0,
            hand_brake=True,
        )
        _call_carla(
            "vehicle.apply_control",
            lambda: vehicle.apply_control(vehicle_control),
            set_current_carla_call,
        )

        last_stationary_frame, stationary_speeds = _wait_for_stationary_vehicle(
            world,
            vehicle,
            config,
            set_current_carla_call,
        )
        report["stationary_check"] = {
            "last_frame_id": last_stationary_frame,
            "consecutive_frames_required": config.stationary_consecutive_frames,
            "measured_speeds_mps": stationary_speeds,
            "speed_threshold_mps": config.stationary_speed_threshold_mps,
            "passed": True,
        }
        first_frame = last_stationary_frame + 1
        final_frame = first_frame + config.frame_count - 1
        sensor_frame_trace.configure(first_frame)
        # Do not subscribe during the warm-up ticks: 1280x720 raw buffers would
        # accumulate in unbounded callback queues and then be discarded.
        camera_transform = carla.Transform(
            carla.Location(
                x=SENSOR_MOUNT["x"],
                y=SENSOR_MOUNT["y"],
                z=SENSOR_MOUNT["z"],
            ),
            carla.Rotation(
                pitch=SENSOR_MOUNT["pitch"],
                yaw=SENSOR_MOUNT["yaw"],
                roll=SENSOR_MOUNT["roll"],
            ),
        )
        for sensor_name, blueprint_id in SENSOR_BLUEPRINTS.items():
            blueprint = blueprints[blueprint_id]
            for attribute, value in (
                ("image_size_x", str(WIDTH)),
                ("image_size_y", str(HEIGHT)),
                ("fov", str(FOV_DEGREES)),
                ("sensor_tick", str(FIXED_DELTA_SECONDS)),
            ):
                _call_carla(
                    f"{sensor_name}_blueprint.set_attribute({attribute})",
                    lambda attribute=attribute, value=value: blueprint.set_attribute(
                        attribute,
                        value,
                    ),
                    set_current_carla_call,
                )
            sensor = _call_carla(
                f"world.spawn_actor(sensor:{sensor_name})",
                lambda: world.spawn_actor(
                    blueprint,
                    camera_transform,
                    attach_to=vehicle,
                    attachment_type=carla.AttachmentType.Rigid,
                ),
                set_current_carla_call,
            )
            if sensor is None:
                raise RuntimeError(f"Could not spawn {sensor_name} camera")
            sensor_actors[sensor_name] = sensor
            owned_actors.append(sensor)
            queues[sensor_name] = queue.Queue()
            measurement_maps[sensor_name] = {}
            _listen_to_sensor(
                sensor_name,
                sensor,
                _sensor_queue_callback(
                    sensor_name,
                    queues[sensor_name],
                    callback_diagnostics,
                    sensor_frame_trace,
                ),
                listener_outcomes,
                sensor_frame_trace,
                set_current_carla_call,
            )

        next_expected_frame = first_frame
        frame_started_at: dict[int, float] = {}
        previous_rgb: NDArray[np.uint8] | None = None
        previous_depth_m: NDArray[np.float64] | None = None
        previous_timestamp: float | None = None
        metrics_csv = directories["reports"] / "baseline_metrics.csv"
        metrics_csv_fields: list[str] | None = None
        manifest_path = directories["metadata"] / "manifest.csv"
        manifest_fields = [
            "frame_id",
            "timestamp",
            "rgb_file",
            "depth_file",
            "optical_flow_file",
            "vehicle_speed_mps",
        ]
        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_handle:
            manifest_writer = csv.DictWriter(
                manifest_handle,
                fieldnames=manifest_fields,
            )
            manifest_writer.writeheader()
            manifest_handle.flush()

            while next_expected_frame <= final_frame:
                tick_frame = int(
                    _call_carla(
                        "capture.world.tick",
                        lambda: world.tick(config.timeout_seconds),
                        set_current_carla_call,
                    )
                )
                sensor_frame_trace.record("world", tick_frame, "world_tick")
                snapshot = _call_carla(
                    "capture.world.get_snapshot",
                    world.get_snapshot,
                    set_current_carla_call,
                )
                snapshot_frame_id = int(snapshot.frame)
                timestamp = float(snapshot.timestamp.elapsed_seconds)
                sensor_frame_trace.record(
                    "world",
                    snapshot_frame_id,
                    "world_snapshot",
                    simulation_timestamp=timestamp,
                    tick_frame_id=tick_frame,
                )
                if snapshot_frame_id != tick_frame:
                    raise FrameSynchronizationError(
                        f"World tick returned {tick_frame}; snapshot is {snapshot.frame}"
                    )
                if not math.isfinite(timestamp):
                    raise ValueError("World snapshot timestamp is non-finite")
                speed = _speed_mps(
                    vehicle,
                    set_current_carla_call,
                    "capture.vehicle.get_velocity",
                )
                if not math.isfinite(speed) or speed > config.stationary_speed_threshold_mps:
                    raise RuntimeError(
                        "Vehicle left stationary threshold during capture: "
                        f"{speed:.6f} m/s at frame {tick_frame}"
                    )
                snapshot_map[tick_frame] = {
                    "timestamp": timestamp,
                    "speed_mps": speed,
                    "vehicle_transform": _transform_to_dict(
                        _call_carla(
                            "capture.vehicle.get_transform",
                            vehicle.get_transform,
                            set_current_carla_call,
                        )
                    ),
                }

                _drain_sensor_queues(
                    queues,
                    measurement_maps,
                    first_frame,
                    final_frame,
                    sensor_frame_trace,
                    next_expected_frame,
                )
                for measurements in measurement_maps.values():
                    for measurement_frame in measurements:
                        frame_started_at.setdefault(
                            measurement_frame,
                            time.monotonic(),
                        )

                while next_expected_frame <= final_frame and all(
                    next_expected_frame in measurement_maps[name]
                    for name in SENSOR_BLUEPRINTS
                ):
                    rgb_measurement = measurement_maps["rgb"].pop(next_expected_frame)
                    depth_measurement = measurement_maps["depth"].pop(next_expected_frame)
                    flow_measurement = measurement_maps["optical_flow"].pop(next_expected_frame)
                    actual_frame, sensor_timestamp = validate_synchronized_measurements(
                        rgb_measurement,
                        depth_measurement,
                        flow_measurement,
                        config.timestamp_tolerance_seconds,
                    )
                    if actual_frame != next_expected_frame:
                        raise FrameSynchronizationError(
                            f"Expected frame {next_expected_frame}, received {actual_frame}"
                        )
                    if previous_timestamp is not None:
                        interval = sensor_timestamp - previous_timestamp
                        if abs(interval - FIXED_DELTA_SECONDS) > config.interval_tolerance_seconds:
                            raise FrameSynchronizationError(
                                f"Timestamp interval {interval:.9g}s does not match "
                                f"{FIXED_DELTA_SECONDS:.9g}s"
                            )
                    if actual_frame not in snapshot_map:
                        raise FrameSynchronizationError(
                            f"No world snapshot recorded for sensor frame {actual_frame}"
                        )
                    snapshot_record = snapshot_map[actual_frame]
                    if abs(snapshot_record["timestamp"] - sensor_timestamp) > (
                        config.timestamp_tolerance_seconds
                    ):
                        raise FrameSynchronizationError(
                            f"Sensor/world timestamp mismatch on frame {actual_frame}"
                        )

                    rgb_bgra = _measurement_array(rgb_measurement)
                    depth_bgra = _measurement_array(depth_measurement)
                    _validate_camera_measurement(flow_measurement)
                    flow = decode_optical_flow(
                        flow_measurement.raw_data,
                        WIDTH,
                        HEIGHT,
                    )
                    rgb_transform = _measurement_transform(rgb_measurement)
                    depth_transform = _measurement_transform(depth_measurement)
                    flow_transform = _measurement_transform(flow_measurement)
                    _validate_sensor_transforms(
                        rgb_transform,
                        depth_transform,
                        flow_transform,
                    )

                    stem = f"frame_{actual_frame:08d}"
                    rgb_rel = Path("rgb") / f"{stem}.png"
                    depth_rel = Path("depth") / f"{stem}.npy"
                    flow_rel = Path("optical_flow") / f"{stem}.npy"
                    rgb_path = config.output_dir.resolve() / rgb_rel
                    depth_path = config.output_dir.resolve() / depth_rel
                    flow_path = config.output_dir.resolve() / flow_rel
                    _write_png(rgb_path, rgb_bgra)
                    # Preserve the exact sensor bytes as uint8 BGRA; no grayscale conversion.
                    np.save(depth_path, depth_bgra, allow_pickle=False)
                    # Store both raw float32 components; no scaling or color conversion.
                    np.save(flow_path, flow, allow_pickle=False)

                    depth_m = decode_carla_depth_bgra(
                        depth_measurement.raw_data,
                        WIDTH,
                        HEIGHT,
                    )
                    rgb_difference = (
                        np.abs(
                            rgb_bgra[:, :, :3].astype(np.int16)
                            - previous_rgb[:, :, :3].astype(np.int16)
                        )
                        .astype(np.uint8)
                        if previous_rgb is not None
                        else None
                    )
                    depth_difference = (
                        np.abs(depth_m - previous_depth_m)
                        if previous_depth_m is not None
                        else None
                    )
                    rgb_mean_difference = (
                        float(np.mean(rgb_difference))
                        if rgb_difference is not None
                        else None
                    )
                    depth_mean_difference = (
                        float(np.mean(depth_difference))
                        if depth_difference is not None
                        else None
                    )

                    flow_summary = calculate_flow_metrics(
                        flow,
                        config.flow_thresholds,
                    )
                    row = _flow_metric_row(
                        actual_frame,
                        sensor_timestamp,
                        flow_summary,
                        rgb_mean_difference,
                        depth_mean_difference,
                    )
                    metrics_csv_fields = _append_csv_row(
                        metrics_csv,
                        row,
                        metrics_csv_fields,
                    )

                    if (len(metrics_rows) % config.visualization_stride) == 0:
                        _render_diagnostics(
                            directories,
                            actual_frame,
                            flow,
                            rgb_difference,
                            depth_difference,
                        )

                    files = {
                        "rgb": str(rgb_rel),
                        "depth_raw_bgra_npy": str(depth_rel),
                        "optical_flow_raw_float32_npy": str(flow_rel),
                    }
                    metadata = build_frame_metadata(
                        actual_frame,
                        sensor_timestamp,
                        files,
                        snapshot_record["vehicle_transform"],
                        rgb_transform,
                        snapshot_record["speed_mps"],
                    )
                    metadata_rows.append(metadata)
                    _atomic_json(
                        directories["metadata"] / "frames.json",
                        {"frames": metadata_rows},
                    )
                    manifest_writer.writerow(
                        {
                            "frame_id": actual_frame,
                            "timestamp": f"{sensor_timestamp:.9f}",
                            "rgb_file": files["rgb"],
                            "depth_file": files["depth_raw_bgra_npy"],
                            "optical_flow_file": files["optical_flow_raw_float32_npy"],
                            "vehicle_speed_mps": f"{snapshot_record['speed_mps']:.9f}",
                        }
                    )
                    manifest_handle.flush()
                    metrics_rows.append(row)
                    report["collected_frames"] = len(metrics_rows)
                    _atomic_json(directories["reports"] / "experiment_report.json", report)

                    previous_rgb = rgb_bgra
                    previous_depth_m = depth_m
                    previous_timestamp = sensor_timestamp
                    next_expected_frame += 1
                    frame_started_at.pop(actual_frame, None)

                if tick_frame >= next_expected_frame:
                    frame_started_at.setdefault(next_expected_frame, time.monotonic())
                    age = time.monotonic() - frame_started_at[next_expected_frame]
                    lag = tick_frame - next_expected_frame
                    if age > config.sensor_timeout_seconds:
                        missing = [
                            name
                            for name in SENSOR_BLUEPRINTS
                            if next_expected_frame not in measurement_maps[name]
                        ]
                        sensor_frame_trace.record(
                            "world",
                            next_expected_frame,
                            "missing_frame_timeout",
                            tick_frame_id=tick_frame,
                        )
                        raise TimeoutError(
                            f"Timed out waiting for frame {next_expected_frame}; "
                            f"missing {missing}"
                        )
                    if lag > config.max_sensor_lag_frames:
                        missing = [
                            name
                            for name in SENSOR_BLUEPRINTS
                            if next_expected_frame not in measurement_maps[name]
                        ]
                        lag_failure_diagnostics = _lag_failure_diagnostics(
                            tick_frame,
                            next_expected_frame,
                            lag,
                            missing,
                            queues,
                            measurement_maps,
                        )
                        sensor_frame_trace.record(
                            "world",
                            next_expected_frame,
                            "missing_frame_lag",
                            tick_frame_id=tick_frame,
                        )
                        raise FrameSynchronizationError(
                            f"Frame {next_expected_frame} is missing after {lag} "
                            f"later ticks; missing {missing}"
                        )
                if next_expected_frame > final_frame:
                    break

        frame_ids = [int(row["frame_id"]) for row in metadata_rows]
        _validate_complete_frame_sequence(frame_ids, config.frame_count)
        report["status"] = "COMPLETE"
        report["capture_completed_utc"] = datetime.now(timezone.utc).isoformat()
        report["first_frame_id"] = metadata_rows[0]["frame_id"]
        report["last_frame_id"] = metadata_rows[-1]["frame_id"]
        report["actual_duration_seconds"] = (
            metadata_rows[-1]["timestamp"] - metadata_rows[0]["timestamp"]
        )
        report["flow_metrics"] = _aggregate_flow_metrics(metrics_rows, config.flow_thresholds)
        report["rgb_depth_difference_note"] = (
            "Frame-to-frame mean absolute differences are stored per frame; "
            "the first frame has no predecessor and therefore empty difference fields."
        )
    except KeyboardInterrupt:
        interrupted = True
        collection_error = "KeyboardInterrupt received; collection interrupted by user"
        report["errors"].append(collection_error)
        report["failure_diagnostics"] = {
            "stage": current_carla_call or "non-CARLA collector operation",
            "current_carla_call": current_carla_call,
            "exception": collection_error,
        }
    except Exception as exc:
        collection_error = f"{type(exc).__name__}: {exc}"
        report["errors"].append(collection_error)
        report["failure_diagnostics"] = {
            "stage": current_carla_call or "non-CARLA collector operation",
            "current_carla_call": current_carla_call,
            "exception": collection_error,
        }
    finally:
        cleanup_errors, cleanup_interrupted = _cleanup_experiment_resources(
            world,
            original_settings,
            original_weather,
            sensor_actors,
            owned_actors,
            set_current_carla_call,
            record_cleanup_failure,
        )
        report["cleanup_errors"].extend(cleanup_errors)
        interrupted = interrupted or cleanup_interrupted
        report["collected_frames"] = len(metadata_rows)

        if interrupted:
            report["status"] = "INTERRUPTED"
        elif report["cleanup_errors"]:
            report["status"] = "FAILED"
            report["errors"].extend(
                error for error in report["cleanup_errors"] if error not in report["errors"]
            )
        elif collection_error is not None:
            report["status"] = "INCOMPLETE" if metadata_rows else "FAILED"
        elif report.get("status") != "COMPLETE":
            report["status"] = "INCOMPLETE"

        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["execution_state"] = (
            "INTERRUPTED" if interrupted else "FINISHED"
        )
        report["callback_diagnostics"] = {
            "by_sensor": callback_diagnostics.snapshot(),
            "lag_failure": lag_failure_diagnostics,
            "listener_outcomes": listener_outcomes,
            "listener_outcomes_note": (
                "A listen() return records local API-call completion only; "
                "it does not verify server publication."
            ),
        }
        report["sensor_frame_trace"] = sensor_frame_trace.snapshot()
        if cleanup_failure_diagnostics:
            report["cleanup_failure_diagnostics"] = cleanup_failure_diagnostics
        _persist_final_outputs(
            directories,
            report,
            metadata_rows,
            metrics_rows,
            config.flow_thresholds,
        )

    return report


def _aggregate_flow_metrics(
    rows: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    if not rows:
        return {}
    result: dict[str, Any] = {}
    numeric_keys = (
        "mean_horizontal_flow",
        "mean_vertical_flow",
        "mean_flow_magnitude",
        "median_flow_magnitude",
        "maximum_flow_magnitude",
        "flow_magnitude_standard_deviation",
        "component_standard_deviation_x",
        "component_standard_deviation_y",
    )
    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        result[key] = {
            "mean_across_frames": float(np.mean(values)),
            "standard_deviation_across_frames": float(np.std(values)),
            "minimum_across_frames": float(np.min(values)),
            "maximum_across_frames": float(np.max(values)),
        }
    result["percentage_pixels_above_magnitude_threshold"] = {
        f"{float(threshold):g}": float(
            np.mean(
                [
                    float(row[f"percentage_above_magnitude_{float(threshold):g}"])
                    for row in rows
                ]
            )
        )
        for threshold in thresholds
    }
    return result


def _write_summary_files(
    reports_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float],
) -> None:
    payload = {
        "frame_count": len(rows),
        "flow_metrics": _aggregate_flow_metrics(rows, thresholds),
        "rgb_depth_frame_differences": [
            {
                "frame_id": row["frame_id"],
                "timestamp": row["timestamp"],
                "rgb_mean_absolute_difference": row["rgb_mean_absolute_difference"],
                "depth_mean_absolute_difference_m": row[
                    "depth_mean_absolute_difference_m"
                ],
            }
            for row in rows
        ],
    }
    _atomic_json(reports_dir / "baseline_metrics.json", payload)


def _parse_thresholds(value: str) -> tuple[float, ...]:
    try:
        thresholds = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Thresholds must be comma-separated numbers") from exc
    if not thresholds or any(not math.isfinite(item) or item < 0 for item in thresholds):
        raise argparse.ArgumentTypeError("Thresholds must be finite and non-negative")
    return thresholds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--timeout-seconds", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stationary-speed-threshold-mps", type=float, default=0.1)
    parser.add_argument("--stationary-consecutive-frames", type=int, default=10)
    parser.add_argument("--stationary-timeout-seconds", type=float, default=60.0)
    parser.add_argument("--sensor-timeout-seconds", type=float, default=20.0)
    parser.add_argument("--max-sensor-lag-frames", type=int, default=8)
    parser.add_argument("--flow-thresholds", type=_parse_thresholds, default=(0.01, 0.05, 0.1))
    args = parser.parse_args(argv)
    config = ExperimentConfig(
        host=args.host,
        port=args.port,
        timeout_seconds=args.timeout_seconds,
        output_dir=args.output_dir,
        stationary_speed_threshold_mps=args.stationary_speed_threshold_mps,
        stationary_consecutive_frames=args.stationary_consecutive_frames,
        stationary_timeout_seconds=args.stationary_timeout_seconds,
        sensor_timeout_seconds=args.sensor_timeout_seconds,
        max_sensor_lag_frames=args.max_sensor_lag_frames,
        flow_thresholds=tuple(args.flow_thresholds),
    )
    try:
        validate_config(config)
        report = collect_experiment(config)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Pilot v3B could not start: {exc}", file=sys.stderr)
        return 2
    print(
        f"Pilot v3B status: {report['status']} "
        f"({report['collected_frames']}/{config.frame_count} synchronized frames)"
    )
    print(f"Output directory: {config.output_dir.resolve()}")
    if report["errors"]:
        print("Error: " + "; ".join(report["errors"]), file=sys.stderr)
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
