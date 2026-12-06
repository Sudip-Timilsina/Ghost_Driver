"""Standalone CARLA sensor-delivery diagnostic.

Run as a module with ``python -m research_dataset.sensor_delivery_diagnostics.trace03_sensor_delivery``.
Importing this module does not import CARLA or start a simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


HOST = "127.0.0.1"
PORT = 2000
TIMEOUT_SECONDS = 10.0
FRAME_COUNT = 100
DRAIN_SECONDS = 5.0
REQUIRED_CARLA_VERSION = "0.9.16"
REQUIRED_MAP = "Town10HD_Opt"
WIDTH = 1280
HEIGHT = 720
FOV_DEGREES = 90.0
FIXED_DELTA_SECONDS = 0.05
VEHICLE_BLUEPRINT = "vehicle.tesla.model3"
SENSOR_BLUEPRINTS = {
    "rgb": "sensor.camera.rgb",
    "depth": "sensor.camera.depth",
    "optical_flow": "sensor.camera.optical_flow",
}
SENSOR_MOUNT = {
    "x": 1.5,
    "y": 0.0,
    "z": 1.4,
    "pitch": 0.0,
    "yaw": 0.0,
    "roll": 0.0,
}
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "runs"


@dataclass(frozen=True)
class DiagnosticConfig:
    host: str = HOST
    port: int = PORT
    timeout: float = TIMEOUT_SECONDS
    frames: int = FRAME_COUNT
    drain_seconds: float = DRAIN_SECONDS
    output_dir: Path = DEFAULT_OUTPUT_DIR


def validate_config(config: DiagnosticConfig) -> None:
    if not config.host.strip():
        raise ValueError("Host must not be empty")
    if (
        isinstance(config.port, bool)
        or not isinstance(config.port, int)
        or not 1 <= config.port <= 65535
    ):
        raise ValueError("Port must be in [1, 65535]")
    if not math.isfinite(config.timeout) or config.timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    if (
        isinstance(config.frames, bool)
        or not isinstance(config.frames, int)
        or config.frames < 1
    ):
        raise ValueError("Frame count must be a positive integer")
    if not math.isfinite(config.drain_seconds) or config.drain_seconds < 0:
        raise ValueError("Drain duration must be finite and non-negative")
    if not isinstance(config.output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")


class CallbackEventRecorder:
    """Thread-safe, unbounded storage for every observed sensor callback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def callback(self, sensor_name: str) -> Callable[[Any], None]:
        def record(measurement: Any) -> None:
            arrival_time = time.monotonic()
            frame_id = measurement.frame
            simulation_timestamp = measurement.timestamp
            event = {
                "sensor_name": sensor_name,
                "frame_id": frame_id,
                "simulation_timestamp": simulation_timestamp,
                "monotonic_arrival_time": arrival_time,
            }
            with self._lock:
                self._events.append(event)

        return record

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            events = [dict(event) for event in self._events]
        return sorted(events, key=lambda event: event["monotonic_arrival_time"])


def analyze_sensor_delivery(
    world_timeline: Sequence[Mapping[str, Any]],
    callback_timeline: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    expected_frame_ids = [event["tick_frame_id"] for event in world_timeline]
    tick_events_by_frame: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for event in world_timeline:
        tick_events_by_frame[event["tick_frame_id"]].append(event)

    sensor_names = list(SENSOR_BLUEPRINTS)
    sensor_names.extend(
        name
        for name in dict.fromkeys(
            str(event["sensor_name"]) for event in callback_timeline
        )
        if name not in SENSOR_BLUEPRINTS
    )

    analysis: dict[str, dict[str, Any]] = {}
    for sensor_name in sensor_names:
        events = [
            event
            for event in callback_timeline
            if event["sensor_name"] == sensor_name
        ]
        observed_frame_ids = [event["frame_id"] for event in events]
        seen_frame_ids: set[Any] = set()
        duplicate_frame_ids: list[Any] = []
        out_of_order_frame_ids: list[Any] = []
        previous_frame_id: Any | None = None
        for frame_id in observed_frame_ids:
            if frame_id in seen_frame_ids:
                duplicate_frame_ids.append(frame_id)
            if previous_frame_id is not None and frame_id < previous_frame_id:
                out_of_order_frame_ids.append(frame_id)
            seen_frame_ids.add(frame_id)
            previous_frame_id = frame_id

        missing_frame_ids = [
            frame_id
            for frame_id in expected_frame_ids
            if frame_id not in seen_frame_ids
        ]
        arrival_delays: list[dict[str, Any]] = []
        for event in events:
            matching_ticks = tick_events_by_frame.get(event["frame_id"], [])
            delay: dict[str, Any] = {
                "frame_id": event["frame_id"],
                "monotonic_arrival_time": event["monotonic_arrival_time"],
                "matching_world_tick_count": len(matching_ticks),
                "seconds_from_tick_call_start": None,
                "seconds_from_tick_return": None,
                "seconds_from_snapshot_observation": None,
            }
            if len(matching_ticks) == 1:
                tick_event = matching_ticks[0]
                arrival_time = event["monotonic_arrival_time"]
                delay.update(
                    {
                        "seconds_from_tick_call_start": (
                            arrival_time
                            - tick_event["tick_call_started_monotonic"]
                        ),
                        "seconds_from_tick_return": (
                            arrival_time - tick_event["tick_return_monotonic"]
                        ),
                        "seconds_from_snapshot_observation": (
                            arrival_time
                            - tick_event["snapshot_observed_monotonic"]
                        ),
                    }
                )
            arrival_delays.append(delay)

        analysis[sensor_name] = {
            "expected_world_tick_frame_ids": expected_frame_ids,
            "observed_callback_frame_ids": observed_frame_ids,
            "missing_frame_ids": missing_frame_ids,
            "duplicate_frame_ids": duplicate_frame_ids,
            "out_of_order_frame_ids": out_of_order_frame_ids,
            "callback_arrival_delays": arrival_delays,
        }
    return analysis


def register_sensor_listener(
    sensor_name: str,
    sensor: Any,
    callback: Callable[[Any], None],
) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "sensor_name": sensor_name,
        "invoked": True,
        "invocation_monotonic_time": time.monotonic(),
        "returned_successfully": False,
        "return_monotonic_time": None,
        "raised_exception": None,
    }
    try:
        sensor.listen(callback)
    except Exception as exc:
        outcome["raised_exception"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "monotonic_time": time.monotonic(),
        }
    else:
        outcome["returned_successfully"] = True
        outcome["return_monotonic_time"] = time.monotonic()
    return outcome


def wait_for_callback_drain(
    drain_seconds: float,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, float]:
    started = monotonic()
    deadline = started + drain_seconds
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        sleep(remaining)
    finished = monotonic()
    return {
        "requested_seconds": drain_seconds,
        "started_monotonic": started,
        "finished_monotonic": finished,
        "duration_seconds": finished - started,
    }


def _settings_summary(settings: Any) -> dict[str, Any]:
    return {
        "synchronous_mode": bool(settings.synchronous_mode),
        "fixed_delta_seconds": settings.fixed_delta_seconds,
    }


def _map_basename(map_name: Any) -> str:
    return str(map_name).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _cleanup_resources(
    world: Any | None,
    original_settings: Any | None,
    sensors: Mapping[str, Any],
    vehicle: Any | None,
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []

    def attempt(operation: str, action: Callable[[], Any]) -> None:
        try:
            result = action()
            if result is False:
                raise RuntimeError("CARLA reported failure")
        except Exception as exc:
            errors.append(
                {
                    "operation": operation,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    for sensor_name, sensor in sensors.items():
        attempt(f"sensor[{sensor_name}].stop", sensor.stop)
    for sensor_name, sensor in sensors.items():
        attempt(f"sensor[{sensor_name}].destroy", sensor.destroy)
    if vehicle is not None:
        attempt("vehicle.destroy", vehicle.destroy)
    if world is not None and original_settings is not None:
        attempt(
            "world.restore_settings",
            lambda: world.apply_settings(original_settings),
        )
    return errors


def _configuration_payload(config: DiagnosticConfig) -> dict[str, Any]:
    configuration = asdict(config)
    configuration["output_dir"] = str(config.output_dir.resolve())
    configuration.update(
        {
            "required_carla_version": REQUIRED_CARLA_VERSION,
            "required_map": REQUIRED_MAP,
            "vehicle_blueprint": VEHICLE_BLUEPRINT,
            "sensor_blueprints": dict(SENSOR_BLUEPRINTS),
            "resolution": [WIDTH, HEIGHT],
            "fov_degrees": FOV_DEGREES,
            "sensor_tick_seconds": FIXED_DELTA_SECONDS,
            "fixed_delta_seconds": FIXED_DELTA_SECONDS,
            "sensor_mount": dict(SENSOR_MOUNT),
        }
    )
    return configuration


def build_report(
    config: DiagnosticConfig,
    environment: Mapping[str, Any],
    listener_outcomes: Mapping[str, Any],
    world_timeline: Sequence[Mapping[str, Any]],
    callback_timeline: Sequence[Mapping[str, Any]],
    durations: Mapping[str, Any],
    cleanup_errors: Sequence[Mapping[str, str]],
    experiment_error: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "experiment": "TRACE03 sensor delivery diagnostic",
        "status": "failed" if experiment_error else "finished",
        "configuration": _configuration_payload(config),
        "environment": dict(environment),
        "listener_outcomes": dict(listener_outcomes),
        "listener_outcomes_note": (
            "A successful listen() return records local API-call completion only; "
            "it does not verify server publication."
        ),
        "world_tick_snapshot_timeline": [dict(event) for event in world_timeline],
        "sensor_callback_timeline": [dict(event) for event in callback_timeline],
        "per_sensor_delivery": analyze_sensor_delivery(
            world_timeline,
            callback_timeline,
        ),
        "durations": dict(durations),
        "cleanup_errors": list(cleanup_errors),
        "experiment_error": dict(experiment_error) if experiment_error else None,
    }


def write_report(
    report: dict[str, Any],
    output_dir: Path,
    now: datetime | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = now or datetime.now(timezone.utc)
    timestamp = timestamp.astimezone(timezone.utc)
    filename = (
        "trace03_sensor_delivery_"
        f"{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    )
    report_path = output_dir / filename
    report["report_path"] = str(report_path.resolve())
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with report_path.open("x", encoding="utf-8", newline="\n") as report_file:
        report_file.write(serialized)
    return report_path


def run_diagnostic(
    config: DiagnosticConfig,
    carla_module: Any | None = None,
) -> dict[str, Any]:
    validate_config(config)
    callback_recorder = CallbackEventRecorder()
    environment: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "host": config.host,
        "port": config.port,
        "required_carla_version": REQUIRED_CARLA_VERSION,
        "required_map": REQUIRED_MAP,
        "carla_client_version": None,
        "carla_server_version": None,
        "versions_compatible": None,
        "map_name": None,
        "map_matches_required": None,
        "original_world_settings": None,
        "applied_world_settings": None,
    }
    listener_outcomes: dict[str, dict[str, Any]] = {}
    world_timeline: list[dict[str, Any]] = []
    cleanup_errors: list[dict[str, str]] = []
    world: Any | None = None
    original_settings: Any | None = None
    vehicle: Any | None = None
    sensors: dict[str, Any] = {}
    capture_started: float | None = None
    capture_finished: float | None = None
    drain_timing: dict[str, float] | None = None
    experiment_error: dict[str, str] | None = None

    try:
        if carla_module is None:
            import carla as carla_module  # type: ignore[import-not-found]

        client = carla_module.Client(config.host, config.port)
        client.set_timeout(config.timeout)
        client_version = str(client.get_client_version())
        server_version = str(client.get_server_version())
        environment["carla_client_version"] = client_version
        environment["carla_server_version"] = server_version
        versions_compatible = (
            client_version == server_version
            and client_version == REQUIRED_CARLA_VERSION
        )
        environment["versions_compatible"] = versions_compatible
        if not versions_compatible:
            raise RuntimeError(
                "CARLA client/server versions must both be "
                f"{REQUIRED_CARLA_VERSION}; got client={client_version}, "
                f"server={server_version}"
            )

        world = client.get_world()
        world_map = world.get_map()
        map_name = str(world_map.name)
        map_matches = _map_basename(map_name) == REQUIRED_MAP
        environment["map_name"] = map_name
        environment["map_matches_required"] = map_matches
        if not map_matches:
            raise RuntimeError(
                f"Required map is {REQUIRED_MAP}; connected map is {map_name}"
            )

        original_settings = world.get_settings()
        capture_settings = world.get_settings()
        environment["original_world_settings"] = _settings_summary(original_settings)
        capture_settings.synchronous_mode = True
        capture_settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        world.apply_settings(capture_settings)
        environment["applied_world_settings"] = _settings_summary(capture_settings)

        blueprint_library = world.get_blueprint_library()
        vehicle_blueprint = blueprint_library.find(VEHICLE_BLUEPRINT)
        vehicle_blueprint.set_attribute("role_name", "ghostdriver_trace03")
        spawn_points = world_map.get_spawn_points()
        for spawn_point in spawn_points:
            vehicle = world.try_spawn_actor(vehicle_blueprint, spawn_point)
            if vehicle is not None:
                break
        if vehicle is None:
            raise RuntimeError("Could not spawn Tesla Model 3 at any spawn point")

        camera_transform = carla_module.Transform(
            carla_module.Location(
                x=SENSOR_MOUNT["x"],
                y=SENSOR_MOUNT["y"],
                z=SENSOR_MOUNT["z"],
            ),
            carla_module.Rotation(
                pitch=SENSOR_MOUNT["pitch"],
                yaw=SENSOR_MOUNT["yaw"],
                roll=SENSOR_MOUNT["roll"],
            ),
        )
        for sensor_name, blueprint_id in SENSOR_BLUEPRINTS.items():
            blueprint = blueprint_library.find(blueprint_id)
            for attribute, value in (
                ("image_size_x", str(WIDTH)),
                ("image_size_y", str(HEIGHT)),
                ("fov", str(FOV_DEGREES)),
                ("sensor_tick", str(FIXED_DELTA_SECONDS)),
            ):
                blueprint.set_attribute(attribute, value)
            sensor = world.spawn_actor(
                blueprint,
                camera_transform,
                attach_to=vehicle,
                attachment_type=carla_module.AttachmentType.Rigid,
            )
            if sensor is None:
                raise RuntimeError(f"Could not spawn {sensor_name} camera")
            sensors[sensor_name] = sensor

        for sensor_name, sensor in sensors.items():
            listener_outcomes[sensor_name] = register_sensor_listener(
                sensor_name,
                sensor,
                callback_recorder.callback(sensor_name),
            )

        capture_started = time.monotonic()
        for _ in range(config.frames):
            tick_call_started = time.monotonic()
            tick_frame_id = world.tick(config.timeout)
            tick_returned = time.monotonic()
            snapshot = world.get_snapshot()
            snapshot_observed = time.monotonic()
            snapshot_frame_id = snapshot.frame
            simulation_timestamp = snapshot.timestamp.elapsed_seconds
            world_timeline.append(
                {
                    "tick_frame_id": tick_frame_id,
                    "snapshot_frame_id": snapshot_frame_id,
                    "simulation_timestamp": simulation_timestamp,
                    "tick_call_started_monotonic": tick_call_started,
                    "tick_return_monotonic": tick_returned,
                    "snapshot_observed_monotonic": snapshot_observed,
                    "tick_snapshot_match": tick_frame_id == snapshot_frame_id,
                }
            )
        capture_finished = time.monotonic()
        drain_timing = wait_for_callback_drain(config.drain_seconds)
    except Exception as exc:
        experiment_error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
    finally:
        if capture_started is not None and capture_finished is None:
            capture_finished = time.monotonic()
        cleanup_errors = _cleanup_resources(
            world,
            original_settings,
            sensors,
            vehicle,
        )

    capture_duration = (
        None
        if capture_started is None or capture_finished is None
        else capture_finished - capture_started
    )
    durations: dict[str, Any] = {
        "capture_started_monotonic": capture_started,
        "capture_finished_monotonic": capture_finished,
        "capture_seconds": capture_duration,
        "drain": drain_timing,
    }
    report = build_report(
        config,
        environment,
        listener_outcomes,
        world_timeline,
        callback_recorder.snapshot(),
        durations,
        cleanup_errors,
        experiment_error,
    )
    write_report(report, config.output_dir)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--timeout", type=float, default=TIMEOUT_SECONDS)
    parser.add_argument("--frames", type=int, default=FRAME_COUNT)
    parser.add_argument("--drain-seconds", type=float, default=DRAIN_SECONDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    config = DiagnosticConfig(
        host=args.host,
        port=args.port,
        timeout=args.timeout,
        frames=args.frames,
        drain_seconds=args.drain_seconds,
        output_dir=args.output_dir,
    )
    try:
        report = run_diagnostic(config)
    except (OSError, ValueError, TypeError) as exc:
        print(f"TRACE03 could not write or configure report: {exc}", file=sys.stderr)
        return 2
    print(f"TRACE03 report: {report['report_path']}")
    if report["experiment_error"] is not None:
        error = report["experiment_error"]
        print(f"TRACE03 experiment failed: {error['type']}: {error['message']}", file=sys.stderr)
        return 1
    if report["cleanup_errors"]:
        print("TRACE03 cleanup reported errors.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
