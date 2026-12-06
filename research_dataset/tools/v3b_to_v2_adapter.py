"""Convert V3B pilot metadata into a conservative Dataset V2 representation.

The adapter preserves source frame identities and timestamps. It does not infer
callback arrivals, flow intervals, independent validation, or research status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

from research_dataset.tools.dataset_metadata import validate_final_dataset_v2


ADAPTER_VERSION = "1.0"
ADAPTER_NAMESPACE = uuid.UUID("61efbe0a-1cee-46a3-a931-968f56d53068")
SENSOR_TYPES = {
    "rgb": ("rgb", "rgb", "png", [720, 1280, 4], "uint8"),
    "depth": ("depth", "depth_raw_bgra_npy", "npy", [720, 1280, 4], "uint8"),
    "optical_flow": (
        "optical_flow",
        "optical_flow_raw_float32_npy",
        "npy",
        [720, 1280, 2],
        "<f4",
    ),
}


@dataclass(frozen=True)
class V3BAdapterResult:
    """V2-shaped dataset and a separate explanation of adapter limitations."""

    dataset: dict[str, Any]
    report: dict[str, Any]


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _transform(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    location = value.get("location")
    rotation = value.get("rotation_degrees")
    if not isinstance(location, Mapping) or not isinstance(rotation, Mapping):
        return None
    values = {
        "location_m": {axis: _number(location.get(axis)) for axis in ("x", "y", "z")},
        "rotation_deg": {
            axis: _number(rotation.get(axis))
            for axis in ("pitch", "yaw", "roll")
        },
    }
    if any(item is None for group in values.values() for item in group.values()):
        return None
    return values


def _mount_transform(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    values = {
        "location_m": {
            axis: _number(value.get(axis))
            for axis in ("x", "y", "z")
        },
        "rotation_deg": {
            axis: _number(value.get(axis))
            for axis in ("pitch", "yaw", "roll")
        },
    }
    if any(item is None for group in values.values() for item in group.values()):
        return None
    return values


def _weather(value: Any) -> dict[str, Any]:
    source = value if isinstance(value, Mapping) else {}
    source_fields = {
        "cloudiness_pct": "cloudiness",
        "precipitation_pct": "precipitation",
        "precipitation_deposits_pct": "precipitation_deposits",
        "wind_intensity_pct": "wind_intensity",
        "sun_azimuth_deg": "sun_azimuth_angle",
        "sun_altitude_deg": "sun_altitude_angle",
        "fog_density_pct": "fog_density",
        "fog_distance_m": "fog_distance",
        "wetness_pct": "wetness",
    }
    return {
        target: _number(source.get(original))
        for target, original in source_fields.items()
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_artifact(
    source_root: Path | None,
    raw_reference: Any,
) -> tuple[str | None, int | None, str | None, str | None]:
    """Return a safe relative path, file size, digest, or an explicit issue."""
    if not isinstance(raw_reference, str) or not raw_reference.strip():
        return None, None, None, "source file reference is missing"

    windows_path = PureWindowsPath(raw_reference)
    if windows_path.is_absolute() or windows_path.drive or ".." in windows_path.parts:
        return None, None, None, "source file reference is not a safe relative path"
    relative_path = windows_path.as_posix()
    if source_root is None:
        return relative_path, None, None, "source directory was not supplied; file was not verified"

    root = source_root.resolve()
    candidate = root.joinpath(*windows_path.parts).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None, None, None, "source file resolves outside the source directory"
    if not candidate.is_file():
        return relative_path, None, None, f"referenced file does not exist: {relative_path}"
    return relative_path, candidate.stat().st_size, _sha256(candidate), None


def _missing(item: str, reason: str, impact: str) -> dict[str, str]:
    return {"item": item, "reason": reason, "impact": impact}


def adapt_v3b_metadata(
    frames_document: Any,
    experiment_config: Any,
    environment: Any,
    experiment_report: Any,
    *,
    source_root: str | Path | None = None,
    dataset_release: str = "v3b-pilot-adapted",
    created_at_utc: str | None = None,
) -> V3BAdapterResult:
    """Adapt V3B JSON metadata without promoting unsupported evidence.

    The returned dataset intentionally remains incomplete under V2 when V3B
    lacks required evidence such as callback observations or vector velocity.
    """
    frames_document = _mapping(frames_document, "frames.json")
    experiment_config = _mapping(experiment_config, "experiment_config.json")
    environment = _mapping(environment, "environment.json")
    experiment_report = _mapping(experiment_report, "experiment_report.json")
    if not isinstance(dataset_release, str) or not dataset_release.strip():
        raise ValueError("dataset_release must be a non-empty string")

    frame_rows = frames_document.get("frames")
    if not isinstance(frame_rows, list):
        raise ValueError("frames.json must contain a 'frames' array")
    root = Path(source_root) if source_root is not None else None
    config_resolution = experiment_config.get("resolution")
    if (
        isinstance(config_resolution, list)
        and len(config_resolution) == 2
        and all(_integer(value) is not None and value > 0 for value in config_resolution)
    ):
        width, height = config_resolution
        missing_resolution = False
    else:
        missing_resolution = True
        width, height = 1280, 720

    started_at = experiment_report.get("started_utc")
    finished_at = experiment_report.get("finished_utc")
    source_status = experiment_report.get("status")
    status_text = source_status.upper() if isinstance(source_status, str) else "UNKNOWN"
    map_name = environment.get("map_name")
    client_version = environment.get("carla_client_version")
    server_version = environment.get("carla_server_version")
    vehicle_blueprint = experiment_config.get("vehicle_blueprint")
    sensor_blueprints = experiment_config.get("sensor_blueprints")
    sensor_blueprints = sensor_blueprints if isinstance(sensor_blueprints, Mapping) else {}
    mount = _mount_transform(experiment_config.get("sensor_mount_relative_to_vehicle"))
    fixed_delta = _number(experiment_config.get("fixed_delta_seconds"))
    fixed_delta_missing = fixed_delta is None or fixed_delta <= 0
    if fixed_delta_missing:
        fixed_delta = 0.05
    capture_frequency = _number(experiment_config.get("capture_fps"))
    capture_frequency_missing = capture_frequency is None or capture_frequency <= 0
    if capture_frequency_missing:
        capture_frequency = 1.0 / fixed_delta
    timestamp_tolerance = _number(experiment_config.get("timestamp_tolerance_seconds"))
    interval_tolerance = _number(experiment_config.get("interval_tolerance_seconds"))
    tolerances_missing = timestamp_tolerance is None or interval_tolerance is None
    # V2 has one tolerance for both frame cadence and sensor/world comparison.
    v2_tolerance = max(timestamp_tolerance or 0.0, interval_tolerance or 0.0)

    identity_source = json.dumps(
        {
            "output_dir": experiment_config.get("output_dir"),
            "started_utc": started_at,
            "first_frame_id": experiment_report.get("first_frame_id"),
            "last_frame_id": experiment_report.get("last_frame_id"),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    session_id = str(uuid.uuid5(ADAPTER_NAMESPACE, identity_source))
    sequence_id = "v3b-stationary-baseline"
    session_finalization_id = f"{session_id}:adapter-finalization:1"
    timestamp_for_manifest = created_at_utc or datetime.now(timezone.utc).isoformat()

    missing: list[dict[str, str]] = [
        _missing(
            "sensor_schedules",
            "V3B stores configured sensor_tick values but no V2 schedule epochs.",
            "The V2 schedule collection remains empty.",
        ),
        _missing(
            "callback_observations",
            "V3B does not record V2 arrival clock IDs, monotonic arrival times, or callback sequence numbers.",
            "Captured measurements have no V2 observation_id and are not structurally complete.",
        ),
        _missing(
            "latency_experiments and latency_delivery_observations",
            "V3B does not perform or record latency experiments.",
            "Both V2 latency collections remain empty.",
        ),
        _missing(
            "split assignments and split manifest",
            "V3B output contains no train/validation/test assignment.",
            "The session split is null and split-manifest validation remains unassessed.",
        ),
        _missing(
            "flow interval and independent validation evidence",
            "V3B documents raw flow components but does not establish their temporal interval, direction, scale, spatial alignment, or an independent reference.",
            "Flow labels remain unverified; no flow-validation records are created.",
        ),
        _missing(
            "research assessments",
            "V3B produces no research-assessment records or suitability evidence.",
            "The V2 assessment collection remains empty.",
        ),
        _missing(
            "session events",
            "V3B stores run errors but does not emit V2 session-event records.",
            "The V2 session_events collection remains empty.",
        ),
        _missing(
            "vehicle actor ID and world velocity vector",
            "V3B records scalar speed and transform, not actor_id or velocity_world_mps.",
            "Vehicle-state entries preserve available values but are incomplete under the V2 schema.",
        ),
        _missing(
            "vehicle control, acceleration, and angular velocity",
            "V3B does not persist per-frame control commands, acceleration, or angular velocity.",
            "These nullable V2 vehicle-state fields remain null.",
        ),
        _missing(
            "camera calibration",
            "V3B does not record camera intrinsics, distortion, or calibration identifiers.",
            "Those sensor-inventory fields remain null.",
        ),
        _missing(
            "route, lighting profile, and scenario seed",
            "V3B does not record these scenario attributes.",
            "Nullable V2 scenario fields remain null.",
        ),
        _missing(
            "source session finalization",
            "V3B run completion is not a V2 finalization; the adapter emits only a non-passing metadata finalization.",
            "No successful V2 finalization is inferred from pilot completion.",
        ),
        _missing(
            "road surface",
            "V3B does not record the road-surface classification.",
            "The explicit 'not_recorded' marker is used where the V2 schema requires a value.",
        ),
    ]

    if fixed_delta_missing:
        missing.append(
            _missing(
                "fixed simulation timestep",
                "experiment_config.json does not contain a valid fixed_delta_seconds value.",
                "The adapter uses the V3B collector's fixed 0.05-second configuration.",
            )
        )
    if capture_frequency_missing:
        missing.append(
            _missing(
                "capture frequency",
                "experiment_config.json does not contain a valid capture_fps value.",
                "The adapter derives frequency from the documented V3B fixed timestep.",
            )
        )
    if tolerances_missing:
        missing.append(
            _missing(
                "timestamp tolerances",
                "One or both configured timestamp tolerances are absent.",
                "V2 uses the available tolerance values, defaulting missing values to zero.",
            )
        )

    if mount is None:
        missing.append(
            _missing(
                "sensor_to_vehicle_transform",
                "The V3B configuration does not contain a complete sensor mount.",
                "Sensor inventory entries use the schema's explicit unresolved values and fail structural validation.",
            )
        )

    if missing_resolution:
        missing.append(
            _missing(
                "camera resolution",
                "experiment_config.json does not contain a valid resolution; the adapter uses the V3B collector's fixed 1280x720 configuration.",
                "Resolution values are sourced from the inspected collector configuration, not from this run's JSON.",
            )
        )
    if _number(experiment_config.get("camera_fov_degrees")) is None:
        missing.append(
            _missing(
                "camera field of view",
                "experiment_config.json does not contain a valid camera_fov_degrees value.",
                "Sensor inventory FOV remains null.",
            )
        )
    if not isinstance(map_name, str) or not map_name:
        missing.append(
            _missing(
                "map_name",
                "The environment report does not contain a verified active map.",
                "The session map is marked not_recorded.",
            )
        )
    if not isinstance(client_version, str) or not client_version:
        missing.append(
            _missing(
                "CARLA client version",
                "environment.json does not contain a verified client version.",
                "The session uses the explicit not_recorded marker.",
            )
        )
    if not isinstance(server_version, str) or not server_version:
        missing.append(
            _missing(
                "CARLA server version",
                "environment.json does not contain a verified server version.",
                "The session uses the explicit not_recorded marker.",
            )
        )
    if not isinstance(vehicle_blueprint, str) or not vehicle_blueprint:
        missing.append(
            _missing(
                "vehicle blueprint",
                "experiment_config.json does not contain a verified vehicle blueprint.",
                "Vehicle-state blueprint identity is marked not_recorded.",
            )
        )
    if not isinstance(started_at, str) or not started_at:
        missing.append(
            _missing(
                "session start time",
                "The source report does not contain started_utc.",
                "The V2 session timestamp remains unresolved.",
            )
        )
    if not isinstance(finished_at, str) or not finished_at:
        missing.append(
            _missing(
                "session end time",
                "The source report does not contain finished_utc.",
                "The V2 session timestamp remains unresolved; adapter time is used only for its generated finalization.",
            )
        )
    if status_text == "UNKNOWN":
        missing.append(
            _missing(
                "source run status",
                "The source report does not contain a status.",
                "The adapter cannot distinguish source completion from failure.",
            )
        )
    weather_data = _weather(environment.get("weather_before_capture"))
    if any(value is None for value in weather_data.values()):
        missing.append(
            _missing(
                "weather_parameters",
                "One or more required weather values are absent from environment.json.",
                "Missing weather values remain null and V2 validation reports them.",
            )
        )

    seen_frame_ids: set[int] = set()
    adapted_rows: list[tuple[Mapping[str, Any], int, float]] = []
    malformed_rows: list[str] = []
    for index, row in enumerate(frame_rows):
        if not isinstance(row, Mapping):
            malformed_rows.append(f"frames/{index} is not an object")
            continue
        frame_id = _integer(row.get("frame_id"))
        timestamp = _number(row.get("timestamp"))
        if frame_id is None or timestamp is None or timestamp < 0:
            malformed_rows.append(
                f"frames/{index} requires a non-negative integer frame_id and finite timestamp"
            )
            continue
        if frame_id in seen_frame_ids:
            malformed_rows.append(f"duplicate source frame_id {frame_id}")
            continue
        seen_frame_ids.add(frame_id)
        adapted_rows.append((row, frame_id, timestamp))
    adapted_rows.sort(key=lambda item: item[1])
    if malformed_rows:
        missing.append(
            _missing(
                "source frame identity integrity",
                "; ".join(malformed_rows),
                "Malformed or duplicate source rows are not converted.",
            )
        )
    if not adapted_rows:
        missing.append(
            _missing(
                "simulation frame bounds",
                "No valid frame IDs and timestamps were available.",
                "Session frame bounds and simulation timestamps remain unresolved.",
            )
        )
    if status_text != "COMPLETE":
        missing.append(
            _missing(
                "simulation end boundary",
                "A non-complete V3B report does not establish that the last captured frame is the final world frame.",
                "The V2 bounds describe the available capture range only; the true session end is unresolved.",
            )
        )

    frame_ids = [item[1] for item in adapted_rows]
    frame_timestamps = [item[2] for item in adapted_rows]
    simulation_start_frame = frame_ids[0] if frame_ids else None
    simulation_end_frame = frame_ids[-1] if frame_ids else None
    simulation_start_timestamp = frame_timestamps[0] if frame_timestamps else None
    simulation_end_timestamp = frame_timestamps[-1] if frame_timestamps else None

    substep_source = environment.get("world_settings_before_capture")
    substep_source = substep_source if isinstance(substep_source, Mapping) else {}
    substepping = substep_source.get("substepping")
    if not isinstance(substepping, bool):
        substepping = None
        missing.append(
            _missing(
                "world substepping state",
                "The pre-capture world settings do not record whether substepping was enabled.",
                "The V2 substepping enabled field remains null.",
            )
        )
    elif substepping:
        missing.append(
            _missing(
                "effective max_substeps",
                "V3B may increase max_substeps to satisfy fixed_delta_seconds but does not persist the effective value.",
                "The V2 effective max_substeps value remains null.",
            )
        )
    max_substep_delta = _number(substep_source.get("max_substep_delta_time"))
    # The collector may increase max_substeps to satisfy the configured step,
    # but does not persist the effective value after that adjustment.
    world_settings = {
        "synchronous_mode": True,
        "fixed_delta_seconds": fixed_delta,
        "capture_frequency_hz": capture_frequency,
        "timestamp_tolerance_seconds": v2_tolerance,
        "substepping": {
            "enabled": substepping,
            "max_substep_delta_time_s": max_substep_delta,
            "max_substeps": None,
        },
    }

    session_sensors: list[dict[str, Any]] = []
    sensor_ids: dict[str, str] = {}
    for name, (sensor_type, _, _, _, _) in SENSOR_TYPES.items():
        blueprint = sensor_blueprints.get(name)
        if not isinstance(blueprint, str) or not blueprint:
            missing.append(
                _missing(
                    f"{name} sensor blueprint",
                    "The experiment configuration does not contain this sensor blueprint.",
                    f"No {name} sensor inventory entry can be generated.",
                )
            )
            continue
        sensor_id = f"{session_id}:{name}"
        sensor_ids[name] = sensor_id
        sensor_attributes = {
            "image_size_x": width,
            "image_size_y": height,
            "fov": _number(experiment_config.get("camera_fov_degrees")),
            "sensor_tick": fixed_delta,
        }
        session_sensors.append(
            {
                "sensor_id": sensor_id,
                "sensor_type": sensor_type,
                "blueprint_id": blueprint,
                "attributes": sensor_attributes,
                "expected_frequency_hz": 1.0 / fixed_delta,
                "width_px": width,
                "height_px": height,
                "fov_horizontal_deg": _number(
                    experiment_config.get("camera_fov_degrees")
                ),
                "intrinsics": None,
                "distortion": None,
                "sensor_to_vehicle_transform": mount,
                "calibration_id": None,
            }
        )

    scenario = {
        "scenario_family": "sensor_baseline",
        "scenario_variant": "optical_flow_pilot_v3b",
        "scenario_phase": "stationary_sensor_capture",
        "event_labels": [],
        "route_id": None,
        "map_name": map_name if isinstance(map_name, str) and map_name else "not_recorded",
        "road_surface": "not_recorded",
        "weather_parameters": weather_data,
        "lighting_profile": None,
        "actor_states": [],
        "scenario_seed": None,
        "custom_assets": [],
    }

    frame_records: list[dict[str, Any]] = []
    flow_labels: list[dict[str, Any]] = []
    for row, frame_id, timestamp in adapted_rows:
        frame_key = f"{session_id}/{sequence_id}/{frame_id}"
        quality_issues = [
            "V3B does not record V2 callback arrival metadata; sensor observation references are unresolved.",
            "V3B records scalar speed but not the vehicle actor ID or world velocity vector.",
        ]
        files = row.get("files")
        files = files if isinstance(files, Mapping) else {}
        camera_transform = _transform(row.get("camera_transform"))
        vehicle_transform = _transform(row.get("vehicle_transform"))
        speed = _number(row.get("vehicle_speed_mps"))
        if camera_transform is None:
            missing.append(
                _missing(
                    f"camera transform for frame {frame_id}",
                    "The source frame has no complete camera_transform.",
                    "Sensor transforms remain null for this frame.",
                )
            )
            quality_issues.append("camera_transform is missing or malformed.")
        if vehicle_transform is None:
            missing.append(
                _missing(
                    f"vehicle transform for frame {frame_id}",
                    "The source frame has no complete vehicle_transform.",
                    "The V2 vehicle world_transform remains null.",
                )
            )
            quality_issues.append("vehicle_transform is missing or malformed.")
        measurements: dict[str, Any] = {}

        for name, (sensor_type, file_key, encoding, shape, dtype) in SENSOR_TYPES.items():
            sensor_id = sensor_ids.get(name)
            if sensor_id is None:
                quality_issues.append(
                    f"{name}: no session sensor inventory identity is available."
                )
                missing.append(
                    _missing(
                        f"{name} measurement for frame {frame_id}",
                        "No matching sensor inventory identity could be generated from the source configuration.",
                        "The measurement is omitted rather than assigned a fabricated sensor reference.",
                    )
                )
                continue
            path, byte_count, digest, artifact_issue = _source_artifact(
                root,
                files.get(file_key),
            )
            if artifact_issue:
                quality_issues.append(f"{name}: {artifact_issue}")
                missing.append(
                    _missing(
                        f"{name} payload for frame {frame_id}",
                        artifact_issue,
                        "The V2 sensor measurement is marked invalid and its payload hash/size remain unresolved.",
                    )
                )
            measurement_status = "captured" if path is not None and digest is not None else "invalid"
            measurement_issues = [
                "V2 callback observation and arrival provenance were not recorded."
            ]
            if artifact_issue:
                measurement_issues.append(artifact_issue)
            measurements[name] = {
                "sensor_id": sensor_id,
                "sensor_type": sensor_type,
                "measurement_status": measurement_status,
                "measurement_frame_id": frame_id,
                "measurement_timestamp_s": timestamp,
                "sensor_transform": camera_transform,
                "raw_path": path,
                "encoding": encoding,
                "shape": shape,
                "dtype": dtype,
                "byte_count": byte_count,
                "sha256": digest,
                "sync_status": "exact",
                "quality_issues": measurement_issues,
                "observation_id": None,
            }

            if name == "optical_flow":
                if path is None:
                    missing.append(
                        _missing(
                            f"flow label for frame {frame_id}",
                            "No safe source optical-flow path is available.",
                            "No flow label is emitted for this frame.",
                        )
                    )
                else:
                    flow_labels.append(
                        {
                            "flow_id": f"{session_id}:flow:{frame_id}",
                            "session_id": session_id,
                            "sequence_id": sequence_id,
                            "measurement_frame_id": frame_id,
                            "measurement_timestamp_s": timestamp,
                            "interval_start_frame_id": None,
                            "interval_end_frame_id": None,
                            "flow_label_status": "unverified",
                            "flow_direction": "unresolved",
                            "coordinate_convention": "unresolved",
                            "flow_units": "raw_component",
                            "flow_timebase": "unresolved",
                            "flow_scale_status": "unresolved",
                            "spatial_alignment_status": "unresolved",
                            "raw_data_ref": path,
                            "raw_dtype": dtype,
                            "raw_shape": shape,
                            "raw_channel_order": ["vx", "vy"],
                            "derived_data_ref": None,
                            "validity_mask_ref": None,
                            "invalid_pixel_policy": "unresolved",
                            "validation_record_ref": None,
                            "accepted_validation_record_id": None,
                        }
                    )

        if speed is None or speed < 0:
            quality_issues.append("vehicle_speed_mps is missing or invalid.")
            missing.append(
                _missing(
                    f"vehicle speed for frame {frame_id}",
                    "The source frame has no finite non-negative vehicle_speed_mps.",
                    "The V2 measured speed and derived km/h value remain unresolved.",
                )
            )
        frame_records.append(
            {
                "frame_key": frame_key,
                "session_id": session_id,
                "sequence_id": sequence_id,
                "frame_id": frame_id,
                "timestamp_s": timestamp,
                "world_snapshot": {"frame_id": frame_id, "timestamp_s": timestamp},
                "vehicle_state": {
                    "actor_id": None,
                    "blueprint_id": (
                        vehicle_blueprint
                        if isinstance(vehicle_blueprint, str)
                        else "not_recorded"
                    ),
                    "world_transform": vehicle_transform,
                    "velocity_world_mps": None,
                    "measured_speed_mps": speed,
                    "measured_speed_kmh": speed * 3.6 if speed is not None else None,
                    "commanded_speed_mps": None,
                    "control_command": None,
                    "control_source": None,
                    "acceleration": None,
                    "angular_velocity": None,
                },
                "scenario_environment": dict(scenario),
                "sensor_measurements": measurements,
                "quality_status": "incomplete",
                "quality_issues": quality_issues,
            }
        )

    rgb_pairs: list[dict[str, Any]] = []
    for source, target in zip(frame_records, frame_records[1:]):
        if target["frame_id"] != source["frame_id"] + 1:
            continue
        delta_t = target["timestamp_s"] - source["timestamp_s"]
        if delta_t <= 0:
            missing.append(
                _missing(
                    "RGB pair timestamp order",
                    f"frame {target['frame_id']} does not follow frame {source['frame_id']} in time",
                    "The pair is not emitted.",
                )
            )
            continue
        rgb_pairs.append(
            {
                "pair_id": f"{session_id}:rgb:{source['frame_id']}:{target['frame_id']}",
                "session_id": session_id,
                "sequence_id": sequence_id,
                "source_frame_id": source["frame_id"],
                "target_frame_id": target["frame_id"],
                "source_timestamp_s": source["timestamp_s"],
                "target_timestamp_s": target["timestamp_s"],
                "delta_t_s": delta_t,
                "source_rgb_ref": source["frame_key"],
                "target_rgb_ref": target["frame_key"],
                "flow_label_ref": None,
                "pair_status": "unresolved",
                "pair_issues": [
                    "RGB frames are consecutive source captures; V3B does not establish the optical-flow temporal interval or V2 callback provenance."
                ],
            }
        )

    source_error_count = len(experiment_report.get("errors", [])) if isinstance(
        experiment_report.get("errors"), list
    ) else 0
    if malformed_rows:
        technical_status = "invalid"
    elif status_text == "FAILED":
        technical_status = "failed"
    else:
        technical_status = "incomplete"
    session_status = technical_status
    status_reasons = [
        "V3B source metadata does not contain all V2 evidence required for a complete session."
    ]
    if status_text != "COMPLETE":
        status_reasons.append(f"Source pilot status was {status_text!r}.")
    if source_error_count:
        status_reasons.append(f"Source pilot report contains {source_error_count} error(s).")

    check_id = "v3b_v2_metadata_completeness"
    check_status = "failed" if technical_status == "failed" else "not_assessed"
    finalization_time = finished_at if isinstance(finished_at, str) else timestamp_for_manifest
    finalization = {
        "finalization_id": session_finalization_id,
        "session_id": session_id,
        "finalized_at_utc": finalization_time,
        "revision": 1,
        "policy_id": "v3b-to-v2-adapter",
        "policy_version": ADAPTER_VERSION,
        "technical_status": technical_status,
        "required_check_ids": [check_id],
        "checks": [
            {
                "check_id": check_id,
                "status": check_status,
                "expected_count": None,
                "observed_count": len(frame_records),
                "failure_reasons": [
                    "This adapter-generated record is not a source finalization."
                ],
                "evidence_refs": [],
            }
        ],
        "failure_reasons": [
            "V2 session finalization remains non-passing because source metadata and evidence are incomplete."
        ],
        "supersedes_finalization_id": None,
    }

    session_record = {
        "schema_version": "2.0",
        "dataset_release": dataset_release,
        "session_id": session_id,
        "sequence_ids": [sequence_id],
        "started_at_utc": started_at,
        "ended_at_utc": finished_at,
        "status": session_status,
        "status_reasons": status_reasons,
        "carla_client_version": client_version or "not_recorded",
        "carla_server_version": server_version or "not_recorded",
        "map_name": map_name if isinstance(map_name, str) and map_name else "not_recorded",
        "world_settings": world_settings,
        "scenario_environment": scenario,
        "sensor_inventory": session_sensors,
        "traffic_manager": None,
        "scenario_seed": None,
        "split": None,
        "asset_and_script_versions": [],
        "coverage_labels": {
            "planned": {},
            "observed": {
                "scenario_families": ["sensor_baseline"],
                "scenario_variants": ["optical_flow_pilot_v3b"],
                "measured_speed_bands": [],
            },
        },
        "simulation_start_frame_id": simulation_start_frame,
        "simulation_end_frame_id": simulation_end_frame,
        "simulation_start_timestamp_s": simulation_start_timestamp,
        "simulation_end_timestamp_s": simulation_end_timestamp,
        "vehicle_configuration": {
            "blueprint_id": (
                vehicle_blueprint if isinstance(vehicle_blueprint, str) else "not_recorded"
            ),
            "attributes": {"role_name": "ghostdriver_v3b"},
        },
        "collection_software_version": "optical_flow_pilot_v3b",
        "configuration_version": ADAPTER_VERSION,
        "target_speed_profile": {
            "mode": "not_applicable",
            "segments": [],
            "reason": "Stationary sensor baseline; V3B does not define a target-speed profile.",
        },
        "validation_policy": {
            "policy_id": "v3b-to-v2-adapter",
            "version": ADAPTER_VERSION,
            "vehicle_speed_consistency": {
                "status": "not_assessed",
                "absolute_tolerance_mps": None,
                "relative_tolerance": None,
                "not_assessed_reason": "V3B records speed magnitude but not the world velocity vector.",
            },
        },
        "current_finalization_id": session_finalization_id,
    }

    dataset = {
        "dataset_manifest": {
            "schema_version": "2.0",
            "dataset_release": dataset_release,
            "created_at_utc": timestamp_for_manifest,
            "release_metadata": {
                "source_collector": "optical_flow_pilot_v3b",
                "adapter": "v3b_to_v2_adapter",
                "adapter_version": ADAPTER_VERSION,
                "source_pilot_status": status_text,
                "session_id_generated_by_adapter": True,
                "sequence_id_generated_by_adapter": True,
                "sensor_ids_generated_by_adapter": True,
            },
        },
        "sessions": [session_record],
        "frames": frame_records,
        "rgb_pairs": rgb_pairs,
        "flow_labels": flow_labels,
        "latency_experiments": [],
        "sensor_schedules": [],
        "callback_observations": [],
        "flow_validation_records": [],
        "session_events": [],
        "session_finalizations": [finalization],
        "research_assessments": [],
        "latency_delivery_observations": [],
    }

    validation = validate_final_dataset_v2(dataset)
    report = {
        "adapter": "v3b_to_v2_adapter",
        "adapter_version": ADAPTER_VERSION,
        "source_status": status_text,
        "result": "INCOMPLETE",
        "generated_session_id": session_id,
        "generated_sequence_id": sequence_id,
        "generated_sensor_ids": dict(sensor_ids),
        "source_frame_ids_preserved": frame_ids,
        "source_timestamps_preserved": frame_timestamps,
        "converted_frame_count": len(frame_records),
        "converted_rgb_pair_count": len(rgb_pairs),
        "converted_flow_label_count": len(flow_labels),
        "missing_information": missing,
        "v2_validation": {
            "result": validation.result,
            "failed_categories": list(validation.failed_categories),
            "unassessed_categories": list(validation.unassessed_categories),
            "issues": [
                {"path": issue.path, "message": issue.message}
                for issue in validation.issues
            ],
        },
        "conversion_notes": [
            "V2 world_settings has one timestamp tolerance; the adapter uses the larger of V3B's synchronization and interval tolerances.",
            "Adapter-generated session, sequence, and sensor IDs are not original CARLA identities.",
        ],
        "note": (
            "V3B completion is not V2 completion. Flow labels remain unverified, "
            "and the adapter-generated finalization is never passed."
        ),
    }
    return V3BAdapterResult(dataset=dataset, report=report)


def adapt_v3b_run(
    input_dir: str | Path,
    *,
    dataset_release: str = "v3b-pilot-adapted",
) -> V3BAdapterResult:
    """Read the documented V3B output layout and adapt it offline."""
    root = Path(input_dir).resolve()
    metadata_dir = root / "metadata"
    frames = json.loads((metadata_dir / "frames.json").read_text(encoding="utf-8"))
    config = json.loads(
        (metadata_dir / "experiment_config.json").read_text(encoding="utf-8")
    )
    environment = json.loads(
        (metadata_dir / "environment.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (root / "reports" / "experiment_report.json").read_text(encoding="utf-8")
    )
    return adapt_v3b_metadata(
        frames,
        config,
        environment,
        report,
        source_root=root,
        dataset_release=dataset_release,
    )


def write_adapter_output(
    result: V3BAdapterResult,
    input_dir: str | Path,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write new V2 and adapter-report files without modifying the source run."""
    source = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    try:
        destination.relative_to(source)
    except ValueError:
        pass
    else:
        raise ValueError("output_dir must not be inside the V3B source run")

    destination.mkdir(parents=True, exist_ok=True)
    dataset_path = destination / "dataset_v2.json"
    report_path = destination / "adapter_report.json"
    for path in (dataset_path, report_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    dataset_path.write_text(
        json.dumps(result.dataset, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps(result.report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return dataset_path, report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline conversion of V3B pilot metadata to incomplete V2 metadata."
    )
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-release", default="v3b-pilot-adapted")
    args = parser.parse_args(argv)
    result = adapt_v3b_run(
        args.input_dir,
        dataset_release=args.dataset_release,
    )
    dataset_path, report_path = write_adapter_output(
        result,
        args.input_dir,
        args.output_dir,
    )
    validation = result.report["v2_validation"]
    print(
        f"Adapter result: {result.report['result']}; "
        f"V2 validation: {validation['result']}; "
        f"frames: {result.report['converted_frame_count']}; "
        f"dataset: {dataset_path}; report: {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
