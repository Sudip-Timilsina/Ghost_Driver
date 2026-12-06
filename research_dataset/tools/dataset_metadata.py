"""Offline metadata validation and session-level dataset splitting.

This module never imports CARLA or accesses collected data unless paths are
explicitly supplied to the split-manifest command.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator, FormatChecker


SCHEMA_VERSION = "1.0"
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "dataset_schema_v1.json"
SCHEMA_VERSION_V2 = "2.0"
SCHEMA_PATH_V2 = Path(__file__).resolve().parents[1] / "schemas" / "dataset_schema_v2.json"
DEFAULT_SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}
RECORD_TYPES = {
    "session",
    "frame",
    "rgb_pair",
    "flow_label",
    "sensor_metadata",
    "vehicle_state",
    "scenario_environment",
    "latency_experiment",
}
CORE_CAMERA_MEASUREMENTS = (
    "rgb",
    "optical_flow",
    "depth",
    "semantic_segmentation",
)
V2_RECORD_TYPES = {
    "dataset_manifest",
    "session",
    "frame",
    "rgb_pair",
    "flow_label",
    "latency_experiment",
    "sensor_schedule",
    "callback_observation",
    "flow_validation_record",
    "session_event",
    "session_finalization",
    "research_assessment",
    "latency_delivery_observation",
}
V2_COLLECTION_TYPES = {
    "sessions": "session",
    "frames": "frame",
    "rgb_pairs": "rgb_pair",
    "flow_labels": "flow_label",
    "latency_experiments": "latency_experiment",
    "sensor_schedules": "sensor_schedule",
    "callback_observations": "callback_observation",
    "flow_validation_records": "flow_validation_record",
    "session_events": "session_event",
    "session_finalizations": "session_finalization",
    "research_assessments": "research_assessment",
    "latency_delivery_observations": "latency_delivery_observation",
}
V2_ONLY_COLLECTIONS = frozenset(V2_COLLECTION_TYPES) - {
    "sessions",
    "frames",
    "rgb_pairs",
    "flow_labels",
    "latency_experiments",
}


@dataclass(frozen=True)
class ValidationIssue:
    """One actionable schema or cross-record validation error."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path or '/'}: {self.message}"


@dataclass(frozen=True)
class RecordStateObservation:
    """An existing record status surfaced without interpreting its meaning."""

    path: str
    field: str
    value: str


@dataclass(frozen=True)
class FinalDatasetValidationReport:
    """Integrated V2 integrity result; valid does not imply research suitability."""

    result: str
    failed_categories: tuple[str, ...]
    issues: tuple[ValidationIssue, ...]
    record_states: tuple[RecordStateObservation, ...]
    unassessed_categories: tuple[str, ...]


class InsufficientSessionsError(ValueError):
    """Raised when there are not enough complete sessions for three splits."""


def _load_schema() -> dict[str, Any]:
    try:
        with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load dataset schema at {SCHEMA_PATH}: {exc}") from exc
    if schema.get("$defs") is None:
        raise RuntimeError(f"Dataset schema has no $defs: {SCHEMA_PATH}")
    return schema


def _load_schema_v2() -> dict[str, Any]:
    try:
        with SCHEMA_PATH_V2.open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load dataset schema at {SCHEMA_PATH_V2}: {exc}") from exc
    if schema.get("$defs") is None:
        raise RuntimeError(f"Dataset schema has no $defs: {SCHEMA_PATH_V2}")
    return schema


def _record_validator(record_type: str) -> Draft202012Validator:
    if record_type not in RECORD_TYPES:
        raise ValueError(
            f"Unknown record type {record_type!r}; expected one of "
            f"{', '.join(sorted(RECORD_TYPES))}"
        )
    root = _load_schema()
    schema = {
        "$schema": root["$schema"],
        "$defs": root["$defs"],
        "$ref": f"#/$defs/{record_type}",
    }
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _record_validator_v2(record_type: str) -> Draft202012Validator:
    if record_type not in V2_RECORD_TYPES:
        raise ValueError(
            f"Unknown V2 record type {record_type!r}; expected one of "
            f"{', '.join(sorted(V2_RECORD_TYPES))}"
        )
    root = _load_schema_v2()
    schema = {
        "$schema": root["$schema"],
        "$defs": root["$defs"],
        "$ref": f"#/$defs/{record_type}",
    }
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _json_path(parts: Sequence[Any]) -> str:
    path = ""
    for part in parts:
        if isinstance(part, int):
            path += f"/{part}"
        else:
            path += "/" + str(part).replace("~", "~0").replace("/", "~1")
    return path or "/"


def validate_record(record_type: str, record: Any) -> list[ValidationIssue]:
    """Validate one record's required fields, types, formats, and ranges."""
    validator = _record_validator(record_type)
    issues = [
        ValidationIssue(_json_path(error.absolute_path), error.message)
        for error in validator.iter_errors(record)
    ]
    issues.extend(_non_finite_number_issues(record))
    if isinstance(record, Mapping):
        issues.extend(_semantic_record_issues(record_type, record))
    return sorted(issues, key=lambda issue: (issue.path, issue.message))


def validate_record_v2(record_type: str, record: Any) -> list[ValidationIssue]:
    """Validate one V2 record structurally without resolving related records."""
    validator = _record_validator_v2(record_type)
    issues = [
        ValidationIssue(_json_path(error.absolute_path), error.message)
        for error in validator.iter_errors(record)
    ]
    issues.extend(_non_finite_number_issues(record))
    return sorted(issues, key=lambda issue: (issue.path, issue.message))


def _non_finite_number_issues(value: Any, path: str = "") -> list[ValidationIssue]:
    """Reject Python NaN/Infinity values, which are outside JSON's number domain."""
    issues: list[ValidationIssue] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"
            issues.extend(_non_finite_number_issues(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            issues.extend(_non_finite_number_issues(child, f"{path}/{index}"))
    elif isinstance(value, float) and not math.isfinite(value):
        issues.append(
            ValidationIssue(path or "/", "must be a finite JSON number")
        )
    return issues


def _semantic_record_issues(
    record_type: str,
    record: Mapping[str, Any],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if record_type == "vehicle_state":
        measured = record.get("measured_speed_mps")
        kmh = record.get("measured_speed_kmh")
        if (
            isinstance(measured, (int, float))
            and not isinstance(measured, bool)
            and isinstance(kmh, (int, float))
            and not isinstance(kmh, bool)
            and (not isinstance(measured, float) or math.isfinite(measured))
            and (not isinstance(kmh, float) or math.isfinite(kmh))
        ):
            try:
                speed_matches = math.isclose(
                    float(kmh),
                    float(measured) * 3.6,
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
            except OverflowError:
                speed_matches = False
            if not speed_matches:
                issues.append(
                    ValidationIssue(
                        "/measured_speed_kmh",
                        "must equal measured_speed_mps multiplied by 3.6",
                    )
                )
    elif record_type == "session":
        inventory = record.get("sensor_inventory")
        if isinstance(inventory, list):
            seen_sensor_ids: set[str] = set()
            for index, sensor in enumerate(inventory):
                if not isinstance(sensor, Mapping):
                    continue
                sensor_id = sensor.get("sensor_id")
                if not isinstance(sensor_id, str):
                    continue
                if sensor_id in seen_sensor_ids:
                    issues.append(
                        ValidationIssue(
                            f"/sensor_inventory/{index}/sensor_id",
                            f"duplicate sensor_id {sensor_id!r} within session",
                        )
                    )
                seen_sensor_ids.add(sensor_id)
    elif record_type == "frame":
        frame_id = record.get("frame_id")
        session_id = record.get("session_id")
        sequence_id = record.get("sequence_id")
        if isinstance(frame_id, int) and not isinstance(frame_id, bool):
            expected_key = f"{session_id}/{sequence_id}/{frame_id}"
            if record.get("frame_key") != expected_key:
                issues.append(
                    ValidationIssue(
                        "/frame_key",
                        f"must equal the stable key {expected_key!r}",
                    )
                )
    elif record_type == "flow_label":
        status = record.get("flow_label_status")
        if status == "validated":
            required_resolved = (
                "flow_direction",
                "coordinate_convention",
                "flow_units",
                "flow_timebase",
                "flow_scale_status",
                "spatial_alignment_status",
            )
            unresolved = [
                field
                for field in required_resolved
                if record.get(field) in (None, "unresolved")
            ]
            if unresolved:
                issues.append(
                    ValidationIssue(
                        "/flow_label_status",
                        "cannot be validated while these properties remain unresolved: "
                        + ", ".join(unresolved),
                    )
                )
            if record.get("flow_scale_status") != "validated":
                issues.append(
                    ValidationIssue("/flow_scale_status", "must be validated for a validated label")
                )
            if record.get("spatial_alignment_status") != "validated":
                issues.append(
                    ValidationIssue(
                        "/spatial_alignment_status",
                        "must be validated for a validated label",
                    )
                )
            if record.get("validation_record_ref") is None:
                issues.append(
                    ValidationIssue(
                        "/validation_record_ref",
                        "is required before flow can be marked validated",
                    )
                )
            if record.get("derived_data_ref") is None:
                issues.append(
                    ValidationIssue(
                        "/derived_data_ref",
                        "validated flow requires a versioned derived label",
                    )
                )
            start = record.get("interval_start_frame_id")
            end = record.get("interval_end_frame_id")
            if not isinstance(start, int) or not isinstance(end, int) or end != start + 1:
                issues.append(
                    ValidationIssue(
                        "/interval_end_frame_id",
                        "validated forward labels require an explicit consecutive frame interval",
                    )
                )
        elif status in ("unverified", "unresolved"):
            resolved_fields = (
                "flow_direction",
                "coordinate_convention",
                "flow_units",
                "flow_timebase",
                "flow_scale_status",
                "spatial_alignment_status",
            )
            asserted = [
                field
                for field in resolved_fields
                if record.get(field) not in (None, "unresolved")
            ]
            if asserted:
                issues.append(
                    ValidationIssue(
                        "/flow_label_status",
                        "unverified CARLA flow must keep interpretation unresolved; "
                        "claimed resolved fields: " + ", ".join(asserted),
                    )
                )
    return issues


def validate_dataset(dataset: Mapping[str, Any]) -> list[ValidationIssue]:
    """Validate manifest record lists plus cross-record identity/synchronization.

    Accepted keys are ``sessions``, ``frames``, ``rgb_pairs``, ``flow_labels``,
    and optional ``latency_experiments``. This function reports issues only; it
    never modifies or repairs input records.
    """
    collection_names = (
        "sessions",
        "frames",
        "rgb_pairs",
        "flow_labels",
        "latency_experiments",
    )
    type_by_collection = {
        "sessions": "session",
        "frames": "frame",
        "rgb_pairs": "rgb_pair",
        "flow_labels": "flow_label",
        "latency_experiments": "latency_experiment",
    }
    issues: list[ValidationIssue] = []
    collections: dict[str, list[Mapping[str, Any]]] = {}
    for collection_name in collection_names:
        values = dataset.get(collection_name, [])
        if not isinstance(values, list):
            issues.append(
                ValidationIssue(f"/{collection_name}", "must be an array of records")
            )
            collections[collection_name] = []
            continue
        collections[collection_name] = [
            item for item in values if isinstance(item, Mapping)
        ]
        for index, record in enumerate(values):
            issues.extend(
                ValidationIssue(
                    f"/{collection_name}/{index}{issue.path if issue.path != '/' else ''}",
                    issue.message,
                )
                for issue in validate_record(type_by_collection[collection_name], record)
            )

    sessions = collections["sessions"]
    frames = collections["frames"]
    pairs = collections["rgb_pairs"]
    flow_labels = collections["flow_labels"]
    sessions_by_id: dict[str, Mapping[str, Any]] = {}
    for index, session in enumerate(sessions):
        session_id = session.get("session_id")
        if not isinstance(session_id, str):
            continue
        if session_id in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"/sessions/{index}/session_id",
                    f"duplicate session_id {session_id!r}",
                )
            )
        else:
            sessions_by_id[session_id] = session

    frames_by_key: dict[str, Mapping[str, Any]] = {}
    frames_by_session_id: dict[tuple[str, int], Mapping[str, Any]] = {}
    frames_by_sequence: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for index, frame in enumerate(frames):
        session_id = frame.get("session_id")
        frame_id = frame.get("frame_id")
        sequence_id = frame.get("sequence_id")
        frame_key = frame.get("frame_key")
        if isinstance(session_id, str) and isinstance(frame_id, int) and not isinstance(frame_id, bool):
            key = (session_id, frame_id)
            if key in frames_by_session_id:
                issues.append(
                    ValidationIssue(
                        f"/frames/{index}/frame_id",
                        f"duplicate frame_id {frame_id} within session {session_id}",
                    )
                )
            else:
                frames_by_session_id[key] = frame
        if isinstance(frame_key, str):
            if frame_key in frames_by_key:
                issues.append(
                    ValidationIssue(
                        f"/frames/{index}/frame_key",
                        f"duplicate frame_key {frame_key!r}",
                    )
                )
            else:
                frames_by_key[frame_key] = frame
        if isinstance(session_id, str) and session_id not in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"/frames/{index}/session_id",
                    f"unknown session_id {session_id!r}",
                )
            )
        elif isinstance(session_id, str) and isinstance(sequence_id, str):
            declared_sequences = sessions_by_id[session_id].get("sequence_ids")
            if isinstance(declared_sequences, list) and sequence_id not in declared_sequences:
                issues.append(
                    ValidationIssue(
                        f"/frames/{index}/sequence_id",
                        f"sequence_id {sequence_id!r} is not declared by its session",
                    )
                )
        if isinstance(session_id, str) and isinstance(sequence_id, str):
            frames_by_sequence[(session_id, sequence_id)].append(frame)
        issues.extend(
            _frame_synchronization_issues(
                frame,
                sessions_by_id.get(session_id) if isinstance(session_id, str) else None,
                f"/frames/{index}",
            )
        )

    for sequence_key, sequence_frames in frames_by_sequence.items():
        ordered = sorted(
            sequence_frames,
            key=lambda item: (
                item.get("frame_id", -1)
                if isinstance(item.get("frame_id"), int)
                else -1
            ),
        )
        session = sessions_by_id.get(sequence_key[0])
        world_settings = session.get("world_settings") if session else None
        if not isinstance(world_settings, Mapping):
            world_settings = {}
        fixed_delta = world_settings.get("fixed_delta_seconds", 0.05)
        tolerance = world_settings.get("timestamp_tolerance_seconds", 0.0)
        for previous, current in zip(ordered, ordered[1:]):
            previous_id = previous.get("frame_id")
            current_id = current.get("frame_id")
            if isinstance(previous_id, int) and isinstance(current_id, int):
                if current_id != previous_id + 1:
                    issues.append(
                        ValidationIssue(
                            "/frames",
                            f"nonconsecutive frames in session/sequence {sequence_key}: "
                            f"{previous_id} then {current_id}",
                        )
                    )
            previous_time = previous.get("timestamp_s")
            current_time = current.get("timestamp_s")
            if (
                isinstance(previous_time, (int, float))
                and isinstance(current_time, (int, float))
                and isinstance(fixed_delta, (int, float))
                and isinstance(tolerance, (int, float))
                and abs((current_time - previous_time) - fixed_delta) > tolerance
            ):
                issues.append(
                    ValidationIssue(
                        "/frames",
                        f"timestamp cadence for session/sequence {sequence_key} "
                        f"is not fixed_delta_seconds={fixed_delta}",
                    )
                )

    pair_ids: set[str] = set()
    pairs_by_id: dict[str, Mapping[str, Any]] = {}
    for index, pair in enumerate(pairs):
        pair_id = pair.get("pair_id")
        if isinstance(pair_id, str):
            if pair_id in pair_ids:
                issues.append(ValidationIssue(f"/rgb_pairs/{index}/pair_id", f"duplicate pair_id {pair_id!r}"))
            pair_ids.add(pair_id)
            pairs_by_id[pair_id] = pair
        issues.extend(
            _pair_reference_issues(
                pair,
                sessions_by_id,
                frames_by_key,
                frames_by_session_id,
                f"/rgb_pairs/{index}",
            )
        )

    flow_by_id: dict[str, Mapping[str, Any]] = {}
    for index, flow in enumerate(flow_labels):
        flow_id = flow.get("flow_id")
        if isinstance(flow_id, str):
            if flow_id in flow_by_id:
                issues.append(
                    ValidationIssue(f"/flow_labels/{index}/flow_id", f"duplicate flow_id {flow_id!r}")
                )
            flow_by_id[flow_id] = flow
        session_id = flow.get("session_id")
        frame_id = flow.get("measurement_frame_id")
        if isinstance(session_id, str) and session_id not in sessions_by_id:
            issues.append(
                ValidationIssue(f"/flow_labels/{index}/session_id", f"unknown session_id {session_id!r}")
            )
        elif isinstance(session_id, str):
            declared_sequences = sessions_by_id[session_id].get("sequence_ids")
            sequence_id = flow.get("sequence_id")
            if isinstance(declared_sequences, list) and sequence_id not in declared_sequences:
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/sequence_id",
                        f"sequence_id {sequence_id!r} is not declared by its session",
                    )
                )
        if isinstance(session_id, str) and isinstance(frame_id, int):
            frame = frames_by_session_id.get((session_id, frame_id))
            if frame is None:
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/measurement_frame_id",
                        "measurement frame is absent from the frame manifest",
                    )
                )
            else:
                session = sessions_by_id.get(session_id)
                world_settings = session.get("world_settings") if session else None
                if not isinstance(world_settings, Mapping):
                    world_settings = {}
                tolerance = world_settings.get("timestamp_tolerance_seconds", 0.0)
                measured_time = flow.get("measurement_timestamp_s")
                frame_time = frame.get("timestamp_s")
                if (
                    isinstance(measured_time, (int, float))
                    and isinstance(frame_time, (int, float))
                    and isinstance(tolerance, (int, float))
                    and abs(measured_time - frame_time) > tolerance
                ):
                    issues.append(
                        ValidationIssue(
                            f"/flow_labels/{index}/measurement_timestamp_s",
                            "does not match the corresponding world-frame timestamp",
                        )
                    )
                measurements = frame.get("sensor_measurements")
                optical_flow = (
                    measurements.get("optical_flow")
                    if isinstance(measurements, Mapping)
                    else None
                )
                if not isinstance(optical_flow, Mapping) or optical_flow.get(
                    "measurement_status"
                ) != "captured":
                    issues.append(
                        ValidationIssue(
                            f"/flow_labels/{index}/measurement_frame_id",
                            "corresponding optical-flow sensor measurement is not captured",
                        )
                    )
                else:
                    if optical_flow.get("measurement_frame_id") != frame_id:
                        issues.append(
                            ValidationIssue(
                                f"/flow_labels/{index}/measurement_frame_id",
                                "must match the optical-flow sensor measurement frame_id",
                            )
                        )
                    optical_time = optical_flow.get("measurement_timestamp_s")
                    if (
                        isinstance(measured_time, (int, float))
                        and isinstance(optical_time, (int, float))
                        and isinstance(tolerance, (int, float))
                        and abs(measured_time - optical_time) > tolerance
                    ):
                        issues.append(
                            ValidationIssue(
                                f"/flow_labels/{index}/measurement_timestamp_s",
                                "must match the optical-flow sensor measurement timestamp",
                            )
                        )

    for index, pair in enumerate(pairs):
        flow_ref = pair.get("flow_label_ref")
        if flow_ref is not None and flow_ref not in flow_by_id:
            issues.append(
                ValidationIssue(
                    f"/rgb_pairs/{index}/flow_label_ref",
                    f"unknown flow_id {flow_ref!r}",
                )
            )
        elif isinstance(flow_ref, str) and flow_ref in flow_by_id:
            flow = flow_by_id[flow_ref]
            if (
                flow.get("session_id") != pair.get("session_id")
                or flow.get("sequence_id") != pair.get("sequence_id")
            ):
                issues.append(
                    ValidationIssue(
                        f"/rgb_pairs/{index}/flow_label_ref",
                        "flow label belongs to a different session or sequence",
                    )
                )
            if flow.get("flow_label_status") == "validated" and (
                flow.get("interval_start_frame_id") != pair.get("source_frame_id")
                or flow.get("interval_end_frame_id") != pair.get("target_frame_id")
            ):
                issues.append(
                    ValidationIssue(
                        f"/rgb_pairs/{index}/flow_label_ref",
                        "validated flow interval does not match the RGB pair",
                    )
                )

    for index, latency in enumerate(collections["latency_experiments"]):
        source_id = latency.get("source_session_id")
        speed_source_id = latency.get("vehicle_speed_source_session_ref")
        if source_id not in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"/latency_experiments/{index}/source_session_id",
                    f"unknown source session {source_id!r}",
                )
            )
        if speed_source_id != source_id:
            issues.append(
                ValidationIssue(
                    f"/latency_experiments/{index}/vehicle_speed_source_session_ref",
                    "must reference the same physical source session as source_session_id",
                )
            )

    return sorted(issues, key=lambda issue: (issue.path, issue.message))


def _epoch_contains_frame(epoch: Mapping[str, Any], frame_id: int) -> bool:
    start = epoch.get("start_frame_id")
    end = epoch.get("end_frame_id_exclusive")
    if not isinstance(start, int) or isinstance(start, bool):
        return False
    if end is not None and (
        not isinstance(end, int) or isinstance(end, bool)
    ):
        return False
    return frame_id >= start and (end is None or frame_id < end)


def _periodic_frame_is_evaluable(
    epoch: Mapping[str, Any],
    frame_id: int,
) -> bool | None:
    """Return True/False for evaluable frame policies, or None if unevaluable."""
    rule = epoch.get("expected_frame_rule")
    if not isinstance(rule, Mapping):
        return None

    kind = rule.get("kind")
    if kind == "every_world_frame":
        return _epoch_contains_frame(epoch, frame_id)
    if kind == "every_n_world_frames":
        period = rule.get("period_frames")
        origin = rule.get("phase_origin_frame_id")
        if (
            not isinstance(period, int)
            or isinstance(period, bool)
            or period < 1
            or not isinstance(origin, int)
            or isinstance(origin, bool)
        ):
            return None
        return (
            frame_id >= origin
            and (frame_id - origin) % period == 0
            and _epoch_contains_frame(epoch, frame_id)
        )
    if kind == "explicit_frame_ids":
        frame_ids = rule.get("frame_ids")
        if not isinstance(frame_ids, list):
            return None
        return frame_id in frame_ids and _epoch_contains_frame(epoch, frame_id)
    if kind in {"event_driven", "versioned_evaluator"}:
        return None
    return None


def _v2_sensor_schedule_and_callback_issues(
    dataset: Mapping[str, Any],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    sessions = dataset.get("sessions")
    schedules = dataset.get("sensor_schedules")
    observations = dataset.get("callback_observations")
    frames = dataset.get("frames")
    if not isinstance(sessions, list):
        sessions = []
    if not isinstance(schedules, list):
        schedules = []
    if not isinstance(observations, list):
        observations = []
    if not isinstance(frames, list):
        frames = []

    sessions_by_id: dict[str, Mapping[str, Any]] = {}
    for index, session in enumerate(sessions):
        if not isinstance(session, Mapping):
            continue
        session_id = session.get("session_id")
        if isinstance(session_id, str):
            if session_id in sessions_by_id:
                continue
            sessions_by_id[session_id] = session

    schedules_by_id: dict[str, Mapping[str, Any]] = {}
    epochs_by_id: dict[tuple[str, str], Mapping[str, Any]] = {}
    seen_schedule_ids: dict[str, int] = {}
    seen_epoch_ids: dict[tuple[str, str], int] = {}
    seen_observation_ids: dict[str, int] = {}
    cross_epoch_ranges: list[tuple[str, str, str, int, int | None, Mapping[str, Any]]] = []
    for schedule_index, schedule in enumerate(schedules):
        if not isinstance(schedule, Mapping):
            continue
        schedule_path = f"/sensor_schedules/{schedule_index}"
        schedule_id = schedule.get("sensor_schedule_id")
        session_id = schedule.get("session_id")
        sensor_id = schedule.get("sensor_id")
        sensor_type = schedule.get("sensor_type")

        if isinstance(schedule_id, str):
            if schedule_id in seen_schedule_ids:
                issues.append(
                    ValidationIssue(
                        f"{schedule_path}/sensor_schedule_id",
                        f"duplicate sensor_schedule_id {schedule_id!r}; "
                        f"first declared at /sensor_schedules/{seen_schedule_ids[schedule_id]}",
                    )
                )
            else:
                seen_schedule_ids[schedule_id] = schedule_index
            if schedule_id not in schedules_by_id:
                schedules_by_id[schedule_id] = schedule

        session = sessions_by_id.get(session_id) if isinstance(session_id, str) else None
        if session is None:
            issues.append(
                ValidationIssue(
                    f"{schedule_path}/session_id",
                    f"unknown session reference {session_id!r}",
                )
            )
        else:
            inventory = session.get("sensor_inventory")
            inventory_by_id = {
                item.get("sensor_id"): item
                for item in inventory
                if isinstance(inventory, list)
                and isinstance(item, Mapping)
                and isinstance(item.get("sensor_id"), str)
            }
            sensor = inventory_by_id.get(sensor_id) if isinstance(sensor_id, str) else None
            if sensor is None:
                issues.append(
                    ValidationIssue(
                        f"{schedule_path}/sensor_id",
                        f"sensor_id {sensor_id!r} is not in session sensor_inventory",
                    )
                )
            elif sensor.get("sensor_type") != sensor_type:
                issues.append(
                    ValidationIssue(
                        f"{schedule_path}/sensor_type",
                        "sensor_type must match the session sensor_inventory entry",
                    )
                )

        epochs = schedule.get("epochs")
        if not isinstance(epochs, list):
            continue
        epoch_ranges: list[tuple[str, int, int | None, Mapping[str, Any]]] = []
        for epoch_index, epoch in enumerate(epochs):
            if not isinstance(epoch, Mapping):
                continue
            epoch_path = f"{schedule_path}/epochs/{epoch_index}"
            epoch_id = epoch.get("epoch_id")
            if isinstance(epoch_id, str) and isinstance(schedule_id, str):
                epoch_scope = (schedule_id, epoch_id)
                if epoch_scope in seen_epoch_ids:
                    issues.append(
                        ValidationIssue(
                            f"{epoch_path}/epoch_id",
                            f"duplicate epoch_id {epoch_id!r} within schedule {schedule_id!r}; "
                            f"first declared at /sensor_schedules/{seen_epoch_ids[epoch_scope]}/epochs",
                        )
                    )
                else:
                    seen_epoch_ids[epoch_scope] = schedule_index
                    epochs_by_id[epoch_scope] = epoch

            start = epoch.get("start_frame_id")
            end = epoch.get("end_frame_id_exclusive")
            if (
                isinstance(start, int)
                and not isinstance(start, bool)
                and end is not None
                and (
                    not isinstance(end, int)
                    or isinstance(end, bool)
                    or end <= start
                )
            ):
                issues.append(
                    ValidationIssue(
                        f"{epoch_path}/end_frame_id_exclusive",
                        "end_frame_id_exclusive must be greater than start_frame_id",
                    )
                )
            elif isinstance(start, int) and not isinstance(start, bool):
                if isinstance(epoch_id, str):
                    epoch_ranges.append((epoch_id, start, end, epoch))

            session_start = session.get("simulation_start_frame_id") if session is not None else None
            session_end = session.get("simulation_end_frame_id") if session is not None else None
            if isinstance(start, int) and not isinstance(start, bool):
                if isinstance(session_start, int) and not isinstance(session_start, bool) and start < session_start:
                    issues.append(
                        ValidationIssue(
                            f"{epoch_path}/start_frame_id",
                            "epoch start precedes the session start frame",
                        )
                    )
                elif session_start is None:
                    issues.append(
                        ValidationIssue(
                            f"{epoch_path}/start_frame_id",
                            "epoch start boundary cannot be assessed because session start frame is missing",
                        )
                    )
                if (
                    end is None
                    and isinstance(session_end, int)
                    and not isinstance(session_end, bool)
                    and start > session_end
                ):
                    issues.append(
                        ValidationIssue(
                            f"{epoch_path}/start_frame_id",
                            "open-ended epoch start exceeds the session inclusive end frame",
                        )
                    )
                if end is not None:
                    if isinstance(session_end, int) and not isinstance(session_end, bool):
                        if end > session_end + 1:
                            issues.append(
                                ValidationIssue(
                                    f"{epoch_path}/end_frame_id_exclusive",
                                    "epoch end exceeds the session inclusive end frame",
                                )
                            )
                    # No issue: when the session has no declared end frame,
                    # the epoch boundary remains unassessable rather than invalid.
                if isinstance(epoch_id, str) and isinstance(session_id, str):
                    cross_epoch_ranges.append(
                        (session_id, sensor_id if isinstance(sensor_id, str) else "", epoch_id, start, end, epoch)
                    )

            tick_status = epoch.get("sensor_tick_status")
            tick = epoch.get("sensor_tick_s")
            if tick_status == "configured" and (
                not isinstance(tick, (int, float))
                or isinstance(tick, bool)
                or tick <= 0
            ):
                issues.append(
                    ValidationIssue(
                        f"{epoch_path}/sensor_tick_s",
                        "configured sensor_tick_status requires a positive sensor_tick_s",
                    )
                )
            if tick_status == "not_applicable" and tick is not None:
                issues.append(
                    ValidationIssue(
                        f"{epoch_path}/sensor_tick_s",
                        "not_applicable sensor_tick_status requires sensor_tick_s to be null",
                    )
                )

            rule = epoch.get("expected_frame_rule")
            if isinstance(rule, Mapping):
                kind = rule.get("kind")
                if kind in {"every_world_frame", "every_n_world_frames", "explicit_frame_ids"}:
                    if tick_status == "not_applicable":
                        issues.append(
                            ValidationIssue(
                                f"{epoch_path}/sensor_tick_status",
                                "periodic or explicitly scheduled policy cannot use not_applicable sensor_tick_status",
                            )
                        )

        for first_index, (first_id, first_start, first_end, _first_epoch) in enumerate(epoch_ranges):
            for second_id, second_start, second_end, _second_epoch in epoch_ranges[first_index + 1:]:
                first_open_end = first_end is None
                second_open_end = second_end is None
                effective_first_end = first_end
                effective_second_end = second_end
                if session is not None:
                    if first_open_end:
                        session_end = session.get("simulation_end_frame_id")
                        effective_first_end = (
                            session_end + 1
                            if isinstance(session_end, int) and not isinstance(session_end, bool)
                            else None
                        )
                    if second_open_end:
                        session_end = session.get("simulation_end_frame_id")
                        effective_second_end = (
                            session_end + 1
                            if isinstance(session_end, int) and not isinstance(session_end, bool)
                            else None
                        )
                if effective_first_end is None:
                    effective_first_end = float("inf")
                if effective_second_end is None:
                    effective_second_end = float("inf")
                if effective_first_end > first_start and effective_second_end > second_start:
                    if first_start < effective_second_end and second_start < effective_first_end:
                        issues.append(
                            ValidationIssue(
                                f"{schedule_path}/epochs",
                                f"epochs {first_id!r} and {second_id!r} overlap",
                            )
                        )

    for first_index, (
        first_session_id,
        first_sensor_id,
        first_epoch_id,
        first_start,
        first_end,
        _first_epoch,
    ) in enumerate(cross_epoch_ranges):
        for (
            second_session_id,
            second_sensor_id,
            second_epoch_id,
            second_start,
            second_end,
            _second_epoch,
        ) in cross_epoch_ranges[first_index + 1:]:
            if first_session_id != second_session_id or first_sensor_id != second_sensor_id:
                continue
            session = sessions_by_id.get(first_session_id)
            session_end = session.get("simulation_end_frame_id") if session is not None else None
            effective_first_end = (
                first_end
                if first_end is not None
                else (session_end + 1 if isinstance(session_end, int) else float("inf"))
            )
            effective_second_end = (
                second_end
                if second_end is not None
                else (session_end + 1 if isinstance(session_end, int) else float("inf"))
            )
            if first_start < effective_second_end and second_start < effective_first_end:
                issues.append(
                    ValidationIssue(
                        "/sensor_schedules",
                        f"epochs {first_epoch_id!r} and {second_epoch_id!r} overlap "
                        f"for session {first_session_id!r} and sensor {first_sensor_id!r}",
                    )
                )

    observations_by_id: dict[str, Mapping[str, Any]] = {}
    received_by_clock: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for observation_index, observation in enumerate(observations):
        if not isinstance(observation, Mapping):
            continue
        observation_path = f"/callback_observations/{observation_index}"
        observation_id = observation.get("observation_id")
        if isinstance(observation_id, str):
            if observation_id in seen_observation_ids:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/observation_id",
                        f"duplicate observation_id {observation_id!r}; "
                        f"first declared at /callback_observations/{seen_observation_ids[observation_id]}",
                    )
                )
            else:
                seen_observation_ids[observation_id] = observation_index
                observations_by_id[observation_id] = observation

        session_id = observation.get("session_id")
        sensor_id = observation.get("sensor_id")
        schedule_id = observation.get("sensor_schedule_id")
        epoch_id = observation.get("epoch_id")
        classifications = observation.get("classifications")
        is_explicit_unexpected = (
            isinstance(classifications, list)
            and "unexpected" in classifications
        )
        schedule = schedules_by_id.get(schedule_id) if isinstance(schedule_id, str) else None
        if schedule is None:
            issues.append(
                ValidationIssue(
                    f"{observation_path}/sensor_schedule_id",
                    f"unknown sensor schedule reference {schedule_id!r}",
                )
                )
        else:
            if schedule.get("session_id") != session_id:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/session_id",
                        "observation session_id does not match referenced sensor schedule",
                    )
                )
            if schedule.get("sensor_id") != sensor_id:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/sensor_id",
                        "observation sensor_id does not match referenced sensor schedule",
                    )
                )
            status = observation.get("callback_status")
            schedule_contradictory = (
                schedule.get("selection_status") != "selected"
                or schedule.get("enabled_status") != "enabled"
            )
            if (
                schedule_contradictory
                and status in {"received", "invalid", "callback_error"}
                and not is_explicit_unexpected
            ):
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/callback_status",
                        "callback associated with an unselected or disabled schedule "
                        "must be classified as unexpected",
                    )
                )

        epoch = None
        if epoch_id is None:
            if not is_explicit_unexpected:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/epoch_id",
                        "callback with schedule association must reference a valid epoch; "
                        "null epoch_id is allowed only with an explicit unexpected classification",
                    )
                )
        elif isinstance(schedule_id, str) and isinstance(epoch_id, str):
            epoch = epochs_by_id.get((schedule_id, epoch_id))
            if epoch is None:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/epoch_id",
                        f"unknown epoch reference {epoch_id!r} for schedule {schedule_id!r}",
                    )
                )
        if epoch is not None and schedule is not None:
            observed = observation.get("observed_simulation")
            expected = observation.get("expected_simulation")
            point = observed if isinstance(observed, Mapping) else expected
            frame_id = point.get("frame_id") if isinstance(point, Mapping) else None
            if (
                isinstance(frame_id, int)
                and not isinstance(frame_id, bool)
                and not _epoch_contains_frame(epoch, frame_id)
            ):
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/epoch_id",
                        f"observation simulation frame {frame_id} is outside epoch {epoch_id!r}",
                    )
                )

        status = observation.get("callback_status")
        if status == "missing":
            if schedule is not None:
                if schedule.get("selection_status") != "selected" or schedule.get("enabled_status") != "enabled":
                    issues.append(
                        ValidationIssue(
                            f"{observation_path}/callback_status",
                            "missing observation requires a selected and enabled sensor",
                        )
                    )
                if epoch is not None:
                    rule = epoch.get("expected_frame_rule")
                    rule_kind = rule.get("kind") if isinstance(rule, Mapping) else None
                    if rule_kind in {"event_driven", "versioned_evaluator"}:
                        issues.append(
                            ValidationIssue(
                                f"{observation_path}/callback_status",
                                f"missing observation is not valid for {rule_kind} sensor schedule",
                            )
                        )
                    expected = observation.get("expected_simulation")
                    expected_frame = expected.get("frame_id") if isinstance(expected, Mapping) else None
                    if (
                        rule_kind in {"every_world_frame", "every_n_world_frames", "explicit_frame_ids"}
                        and isinstance(expected_frame, int)
                        and not isinstance(expected_frame, bool)
                    ):
                        evaluable = _periodic_frame_is_evaluable(epoch, expected_frame)
                        if evaluable is False:
                            issues.append(
                                ValidationIssue(
                                    f"{observation_path}/expected_simulation/frame_id",
                                    "missing observation is not at a valid periodic slot",
                                )
                            )
                    expected = observation.get("expected_simulation")
                    expected_frame = expected.get("frame_id") if isinstance(expected, Mapping) else None
                    expected_timestamp = expected.get("timestamp_s") if isinstance(expected, Mapping) else None
                    if isinstance(expected_frame, int) and isinstance(expected_timestamp, (int, float)):
                        matching_frame = next(
                            (
                                frame
                                for frame in frames
                                if isinstance(frame, Mapping)
                                and frame.get("session_id") == session_id
                                and frame.get("frame_id") == expected_frame
                            ),
                            None,
                        )
                        sync = epoch.get("synchronization_requirements")
                        sync_policy = sync.get("policy") if isinstance(sync, Mapping) else None
                        if sync_policy == "exact_frame_and_configured_timestamp_tolerance" and matching_frame is not None:
                            schedule_session = sessions_by_id.get(session_id) if isinstance(session_id, str) else None
                            world_settings = (
                                schedule_session.get("world_settings")
                                if isinstance(schedule_session, Mapping)
                                else None
                            )
                            tolerance = (
                                world_settings.get("timestamp_tolerance_seconds")
                                if isinstance(world_settings, Mapping)
                                else None
                            )
                            frame_timestamp = matching_frame.get("timestamp_s")
                            if (
                                isinstance(tolerance, (int, float))
                                and not isinstance(tolerance, bool)
                                and tolerance >= 0
                                and isinstance(frame_timestamp, (int, float))
                                and abs(expected_timestamp - frame_timestamp) > tolerance
                            ):
                                issues.append(
                                    ValidationIssue(
                                        f"{observation_path}/expected_simulation/timestamp_s",
                                        "missing observation timestamp differs from world timing "
                                        "beyond the configured session tolerance",
                                    )
                                )
        elif status == "invalid":
            if observation.get("arrival") is None or observation.get("observed_simulation") is None:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/callback_status",
                        "invalid callback must retain arrival and observed-simulation evidence",
                    )
                )
        elif status == "callback_error":
            if observation.get("reason") is None or observation.get("callback_error_code") is None:
                issues.append(
                    ValidationIssue(
                        f"{observation_path}/callback_status",
                        "callback_error requires reason and callback_error_code",
                    )
                )

        if status == "received":
            arrival = observation.get("arrival")
            observed = observation.get("observed_simulation")
            expected = observation.get("expected_simulation")
            if not isinstance(arrival, Mapping) or not isinstance(observed, Mapping):
                continue

            clock_id = arrival.get("arrival_clock_id")
            sequence = arrival.get("arrival_sequence")
            monotonic = arrival.get("arrival_monotonic_ns")
            if (
                isinstance(clock_id, str)
                and isinstance(sequence, int)
                and not isinstance(sequence, bool)
                and isinstance(monotonic, int)
                and not isinstance(monotonic, bool)
            ):
                received_by_clock[clock_id].append((sequence, monotonic, observation_index))

            if isinstance(expected, Mapping) and epoch is not None:
                expected_frame = expected.get("frame_id")
                observed_frame = observed.get("frame_id")
                evaluable = _periodic_frame_is_evaluable(epoch, expected_frame) if isinstance(expected_frame, int) else None
                if evaluable is False:
                    issues.append(
                        ValidationIssue(
                            f"{observation_path}/expected_simulation/frame_id",
                            "received callback expected frame is not a valid slot for the epoch policy",
                        )
                    )
                if (
                    isinstance(expected_frame, int)
                    and isinstance(observed_frame, int)
                    and expected_frame != observed_frame
                ):
                    issues.append(
                        ValidationIssue(
                            f"{observation_path}/observed_simulation/frame_id",
                            "received callback observed frame differs from expected frame",
                        )
                    )
                expected_timestamp = expected.get("timestamp_s")
                observed_timestamp = observed.get("timestamp_s")
                sync = epoch.get("synchronization_requirements")
                sync_policy = sync.get("policy") if isinstance(sync, Mapping) else None
                if (
                    sync_policy == "exact_frame_and_configured_timestamp_tolerance"
                    and isinstance(expected_timestamp, (int, float))
                    and isinstance(observed_timestamp, (int, float))
                ):
                    schedule_session = sessions_by_id.get(session_id) if isinstance(session_id, str) else None
                    world_settings = (
                        schedule_session.get("world_settings")
                        if isinstance(schedule_session, Mapping)
                        else None
                    )
                    tolerance = (
                        world_settings.get("timestamp_tolerance_seconds")
                        if isinstance(world_settings, Mapping)
                        else None
                    )
                    if (
                        isinstance(tolerance, (int, float))
                        and not isinstance(tolerance, bool)
                        and tolerance >= 0
                    ):
                        if abs(observed_timestamp - expected_timestamp) > tolerance:
                            issues.append(
                                ValidationIssue(
                                    f"{observation_path}/observed_simulation/timestamp_s",
                                    "received callback timestamp differs from expected timestamp "
                                    "beyond the configured session tolerance",
                                )
                            )

            classifications = observation.get("classifications")
            if (
                isinstance(classifications, list)
                and "duplicate" in classifications
            ):
                duplicate_id = observation.get("duplicate_of_observation_id")
                target = observations_by_id.get(duplicate_id) if isinstance(duplicate_id, str) else None
                target_arrival = target.get("arrival") if isinstance(target, Mapping) else None
                ordering_established = False
                if isinstance(target_arrival, Mapping) and isinstance(arrival, Mapping):
                    target_clock = target_arrival.get("arrival_clock_id")
                    current_clock = arrival.get("arrival_clock_id")
                    target_sequence = target_arrival.get("arrival_sequence")
                    current_sequence = arrival.get("arrival_sequence")
                    target_monotonic = target_arrival.get("arrival_monotonic_ns")
                    current_monotonic = arrival.get("arrival_monotonic_ns")
                    if (
                        target_clock == current_clock
                        and isinstance(target_sequence, int)
                        and not isinstance(target_sequence, bool)
                        and isinstance(current_sequence, int)
                        and not isinstance(current_sequence, bool)
                    ):
                        if target_sequence < current_sequence:
                            ordering_established = True
                        elif (
                            target_sequence == current_sequence
                            and isinstance(target_monotonic, int)
                            and not isinstance(target_monotonic, bool)
                            and isinstance(current_monotonic, int)
                            and not isinstance(current_monotonic, bool)
                            and target_monotonic < current_monotonic
                        ):
                            ordering_established = True
                if (
                    target is None
                    or target.get("callback_status") != "received"
                    or "duplicate" in (target.get("classifications") if isinstance(target.get("classifications"), list) else [])
                    or target.get("session_id") != session_id
                    or target.get("sensor_id") != sensor_id
                    or target.get("sensor_schedule_id") != schedule_id
                    or target.get("epoch_id") != epoch_id
                    or not ordering_established
                ):
                    issues.append(
                        ValidationIssue(
                            f"{observation_path}/duplicate_of_observation_id",
                            "duplicate must reference a valid earlier received observation "
                            "from the same session, sensor, schedule, and epoch context",
                        )
                    )
                if observation.get("measurement_ref") is not None:
                    issues.append(
                        ValidationIssue(
                            f"{observation_path}/measurement_ref",
                            "duplicate observation must not introduce a second accepted measurement",
                        )
                    )

    for clock_id, arrivals in received_by_clock.items():
        arrivals.sort(key=lambda item: item[0])
        previous_sequence: int | None = None
        previous_monotonic: int | None = None
        for sequence, monotonic, observation_index in arrivals:
            if previous_sequence is not None and sequence > previous_sequence:
                if previous_monotonic is not None and monotonic < previous_monotonic:
                    issues.append(
                        ValidationIssue(
                            f"/callback_observations/{observation_index}/arrival/arrival_monotonic_ns",
                            f"monotonic arrival time decreased as arrival sequence increased within clock_id {clock_id!r}",
                        )
                    )
            previous_sequence = sequence
            previous_monotonic = monotonic

    return issues


def _v2_session_finalization_issues(
    dataset: Mapping[str, Any],
) -> list[ValidationIssue]:
    """Validate Stage 2B finalization references, revision chains, and status authority."""
    issues: list[ValidationIssue] = []
    sessions = dataset.get("sessions")
    finalizations = dataset.get("session_finalizations")
    if not isinstance(sessions, list):
        sessions = []
    if not isinstance(finalizations, list):
        finalizations = []

    sessions_by_id: dict[str, Mapping[str, Any]] = {}
    for index, session in enumerate(sessions):
        if not isinstance(session, Mapping):
            continue
        session_id = session.get("session_id")
        if isinstance(session_id, str):
            if session_id not in sessions_by_id:
                sessions_by_id[session_id] = session

    finalizations_by_id: dict[str, Mapping[str, Any]] = {}
    seen_finalization_ids: dict[str, int] = {}
    for index, finalization in enumerate(finalizations):
        if not isinstance(finalization, Mapping):
            continue
        path = f"/session_finalizations/{index}"
        finalization_id = finalization.get("finalization_id")
        session_id = finalization.get("session_id")

        if isinstance(finalization_id, str):
            if finalization_id in seen_finalization_ids:
                issues.append(
                    ValidationIssue(
                        f"{path}/finalization_id",
                        f"duplicate finalization_id {finalization_id!r}; "
                        f"first declared at /session_finalizations/{seen_finalization_ids[finalization_id]}",
                    )
                )
            else:
                seen_finalization_ids[finalization_id] = index
                finalizations_by_id[finalization_id] = finalization

        if not isinstance(session_id, str) or session_id not in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"{path}/session_id",
                    f"unknown session reference {session_id!r}",
                )
            )

    finalizations_by_session: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, finalization in enumerate(finalizations):
        if not isinstance(finalization, Mapping):
            continue
        session_id = finalization.get("session_id")
        if isinstance(session_id, str) and session_id in sessions_by_id:
            finalizations_by_session[session_id].append((index, finalization))

    status_by_finalization: dict[str, str] = {
        "passed": "complete",
        "incomplete": "incomplete",
        "failed": "failed",
        "invalid": "invalid",
    }

    for session_id, session in sessions_by_id.items():
        session_path = f"/sessions"
        session_status = session.get("status")
        current_id = session.get("current_finalization_id")
        records = finalizations_by_session.get(session_id, [])

        if session_status == "running" and (current_id is not None or records):
            issues.append(
                ValidationIssue(
                    f"{session_path}/current_finalization_id",
                    "running session cannot have a finalization or current_finalization_id",
                )
            )

        finalized_status = session_status in {"complete", "incomplete", "failed", "invalid"}
        if finalized_status and not records:
            issues.append(
                ValidationIssue(
                    f"{session_path}",
                    f"session status {session_status!r} is finalized but has no session finalization",
                )
            )

        if not records:
            continue

        revisions: dict[int, tuple[int, Mapping[str, Any]]] = {}
        for index, record in records:
            revision = record.get("revision")
            if not isinstance(revision, int) or isinstance(revision, bool):
                continue
            if revision in revisions:
                first_index, _ = revisions[revision]
                issues.append(
                    ValidationIssue(
                        f"/session_finalizations/{index}/revision",
                        f"duplicate revision {revision} within session {session_id!r}; "
                        f"first declared at /session_finalizations/{first_index}",
                    )
                )
            else:
                revisions[revision] = (index, record)

        expected_revisions = sorted(revisions)
        if expected_revisions:
            for revision in range(1, max(expected_revisions) + 1):
                if revision not in revisions:
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations",
                            f"revision sequence gap in session {session_id!r}: missing revision {revision}",
                        )
                    )

        for revision, (index, record) in revisions.items():
            supersedes = record.get("supersedes_finalization_id")
            if revision == 1:
                if supersedes is not None:
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations/{index}/supersedes_finalization_id",
                            "revision 1 must have supersedes_finalization_id = null",
                        )
                    )
            else:
                if not isinstance(supersedes, str):
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations/{index}/supersedes_finalization_id",
                            f"revision {revision} must supersede the immediately preceding revision",
                        )
                    )
                    continue
                if supersedes == record.get("finalization_id"):
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations/{index}/supersedes_finalization_id",
                            "a finalization cannot supersede itself",
                        )
                    )
                    continue
                predecessor = revisions.get(revision - 1)
                if predecessor is None:
                    continue
                predecessor_index, predecessor_record = predecessor
                predecessor_id = predecessor_record.get("finalization_id")
                if supersedes != predecessor_id:
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations/{index}/supersedes_finalization_id",
                            f"revision {revision} must supersede revision {revision - 1} "
                            f"finalization {predecessor_id!r}",
                        )
                    )
                target = finalizations_by_id.get(supersedes)
                if target is None:
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations/{index}/supersedes_finalization_id",
                            f"missing superseded finalization {supersedes!r}",
                        )
                    )
                elif target.get("session_id") != session_id:
                    issues.append(
                        ValidationIssue(
                            f"/session_finalizations/{index}/supersedes_finalization_id",
                            "superseded finalization belongs to a different session",
                        )
                    )

        terminal_records: list[tuple[int, Mapping[str, Any]]] = []
        superseded_ids: set[str] = set()
        for index, record in records:
            supersedes = record.get("supersedes_finalization_id")
            if isinstance(supersedes, str):
                superseded_ids.add(supersedes)
        for index, record in records:
            finalization_id = record.get("finalization_id")
            if isinstance(finalization_id, str) and finalization_id not in superseded_ids:
                terminal_records.append((index, record))

        if len(terminal_records) != 1:
            issues.append(
                ValidationIssue(
                    f"/sessions",
                    f"session {session_id!r} must have exactly one authoritative terminal "
                    f"finalization; found {len(terminal_records)}",
                )
            )
        else:
            authoritative_index, authoritative = terminal_records[0]
            authoritative_id = authoritative.get("finalization_id")
            if current_id != authoritative_id:
                issues.append(
                    ValidationIssue(
                        f"/sessions",
                        f"session current_finalization_id must equal authoritative "
                        f"finalization {authoritative_id!r}",
                    )
                )

            technical_status = authoritative.get("technical_status")
            expected_session_status = status_by_finalization.get(
                technical_status
            ) if isinstance(technical_status, str) else None
            if expected_session_status is not None and session_status != expected_session_status:
                issues.append(
                    ValidationIssue(
                        f"/sessions",
                        f"session status {session_status!r} is inconsistent with authoritative "
                        f"finalization technical_status {technical_status!r}; "
                        f"expected {expected_session_status!r}",
                    )
                )

            checks = authoritative.get("checks")
            if isinstance(checks, list) and technical_status == "passed":
                for check_index, check in enumerate(checks):
                    if isinstance(check, Mapping) and check.get("status") in {"failed", "not_assessed"}:
                        issues.append(
                            ValidationIssue(
                                f"/session_finalizations/{authoritative_index}/checks/{check_index}/status",
                                f"passed finalization cannot contain {check.get('status')} check",
                            )
                        )

        incoming_supersessions: dict[str, list[str]] = defaultdict(list)
        records_by_id: dict[str, tuple[int, Mapping[str, Any]]] = {}
        for index, record in records:
            finalization_id = record.get("finalization_id")
            if isinstance(finalization_id, str):
                records_by_id[finalization_id] = (index, record)
            supersedes = record.get("supersedes_finalization_id")
            if isinstance(supersedes, str):
                incoming_supersessions[supersedes].append(
                    finalization_id if isinstance(finalization_id, str) else ""
                )
        for target_id, successor_ids in incoming_supersessions.items():
            unique_successors = {item for item in successor_ids if item}
            if len(unique_successors) > 1:
                issues.append(
                    ValidationIssue(
                        f"/session_finalizations",
                        f"branching supersession chain in session {session_id!r}: "
                        f"{target_id!r} is superseded by multiple revisions",
                    )
                )

        if terminal_records:
            terminal_id = terminal_records[0][1].get("finalization_id")
            visited: set[str] = set()
            current_id = terminal_id if isinstance(terminal_id, str) else None
            cycle_detected = False
            while isinstance(current_id, str):
                if current_id in visited:
                    cycle_detected = True
                    break
                visited.add(current_id)
                record_entry = records_by_id.get(current_id)
                if record_entry is None:
                    break
                _, record = record_entry
                current_id = record.get("supersedes_finalization_id")
                if not isinstance(current_id, str):
                    break
            if cycle_detected:
                issues.append(
                    ValidationIssue(
                        f"/session_finalizations",
                        f"cyclic finalization supersession chain in session {session_id!r}",
                    )
                )
            disconnected = set(records_by_id) - visited
            if disconnected:
                issues.append(
                    ValidationIssue(
                        f"/session_finalizations",
                        f"disconnected finalization chain in session {session_id!r}: "
                        f"unreachable records {sorted(disconnected)!r}",
                    )
                )

    return issues


def _v2_flow_validation_issues(
    dataset: Mapping[str, Any],
) -> list[ValidationIssue]:
    """Validate Stage 2C links between flow labels, RGB pairs, and evidence."""
    issues: list[ValidationIssue] = []
    flow_labels = dataset.get("flow_labels")
    rgb_pairs = dataset.get("rgb_pairs")
    validation_records = dataset.get("flow_validation_records")
    frames = dataset.get("frames")
    callbacks = dataset.get("callback_observations")

    flow_labels = flow_labels if isinstance(flow_labels, list) else []
    rgb_pairs = rgb_pairs if isinstance(rgb_pairs, list) else []
    validation_records = validation_records if isinstance(validation_records, list) else []
    frames = frames if isinstance(frames, list) else []
    callbacks = callbacks if isinstance(callbacks, list) else []

    def index_records(
        records: list[Any],
        id_field: str,
        collection: str,
    ) -> dict[str, Mapping[str, Any]]:
        indexed: dict[str, Mapping[str, Any]] = {}
        first_indexes: dict[str, int] = {}
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                continue
            record_id = record.get(id_field)
            if not isinstance(record_id, str):
                continue
            if record_id in indexed:
                issues.append(
                    ValidationIssue(
                        f"/{collection}/{index}/{id_field}",
                        f"duplicate {id_field} {record_id!r}; "
                        f"first declared at /{collection}/{first_indexes[record_id]}",
                    )
                )
                continue
            indexed[record_id] = record
            first_indexes[record_id] = index
        return indexed

    flows_by_id = index_records(flow_labels, "flow_id", "flow_labels")
    pairs_by_id = index_records(rgb_pairs, "pair_id", "rgb_pairs")
    validations_by_id = index_records(
        validation_records,
        "validation_record_id",
        "flow_validation_records",
    )

    payload_refs_by_session: dict[str, set[str]] = defaultdict(set)
    frame_refs_by_session: dict[str, set[str]] = defaultdict(set)
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        session_id = frame.get("session_id")
        if not isinstance(session_id, str):
            continue
        frame_key = frame.get("frame_key")
        if isinstance(frame_key, str):
            frame_refs_by_session[session_id].add(frame_key)
        measurements = frame.get("sensor_measurements")
        if isinstance(measurements, Mapping):
            for measurement in measurements.values():
                if isinstance(measurement, Mapping):
                    raw_path = measurement.get("raw_path")
                    if isinstance(raw_path, str):
                        payload_refs_by_session[session_id].add(raw_path)
    for callback in callbacks:
        if isinstance(callback, Mapping):
            session_id = callback.get("session_id")
            payload_ref = callback.get("payload_ref")
            if isinstance(session_id, str) and isinstance(payload_ref, str):
                payload_refs_by_session[session_id].add(payload_ref)

    # Records are indexed by stable IDs before links are checked, so references
    # work independently of collection ordering.
    for index, validation in enumerate(validation_records):
        if not isinstance(validation, Mapping):
            continue
        path = f"/flow_validation_records/{index}"
        validation_id = validation.get("validation_record_id")
        flow_id = validation.get("flow_label_id")
        pair_id = validation.get("rgb_pair_ref")
        flow = flows_by_id.get(flow_id) if isinstance(flow_id, str) else None
        pair = pairs_by_id.get(pair_id) if isinstance(pair_id, str) else None

        if flow is None:
            issues.append(
                ValidationIssue(
                    f"{path}/flow_label_id",
                    f"unknown flow label reference {flow_id!r}",
                )
            )
        if pair is None:
            issues.append(
                ValidationIssue(
                    f"{path}/rgb_pair_ref",
                    f"unknown RGB pair reference {pair_id!r}",
                )
            )
        if flow is None or pair is None:
            continue

        flow_session = flow.get("session_id")
        pair_session = pair.get("session_id")
        if flow_session != pair_session:
            issues.append(
                ValidationIssue(
                    path,
                    "flow label and RGB pair must belong to the same session",
                )
            )
        session_id = flow_session if isinstance(flow_session, str) else None

        if flow.get("sequence_id") != pair.get("sequence_id"):
            issues.append(
                ValidationIssue(
                    path,
                    "flow label and RGB pair sequence_id values must match",
                )
            )
        pair_flow_ref = pair.get("flow_label_ref")
        if pair_flow_ref != flow_id:
            issues.append(
                ValidationIssue(
                    f"/rgb_pairs",
                    f"RGB pair {pair_id!r} flow_label_ref must match flow label {flow_id!r}",
                )
            )

        source_frame = pair.get("source_frame_id")
        target_frame = pair.get("target_frame_id")
        validation_interval = (
            validation.get("interval_start_frame_id"),
            validation.get("interval_end_frame_id"),
        )
        pair_interval = (source_frame, target_frame)
        if validation_interval != pair_interval:
            issues.append(
                ValidationIssue(
                    f"{path}/interval_start_frame_id",
                    "validation interval must match the RGB pair source and target frame IDs",
                )
            )
        flow_start = flow.get("interval_start_frame_id")
        flow_end = flow.get("interval_end_frame_id")
        if flow_start is not None and flow_start != source_frame:
            issues.append(
                ValidationIssue(
                    f"/flow_labels",
                    f"flow label {flow_id!r} interval_start_frame_id does not match RGB pair source frame",
                )
            )
        if flow_end is not None and flow_end != target_frame:
            issues.append(
                ValidationIssue(
                    f"/flow_labels",
                    f"flow label {flow_id!r} interval_end_frame_id does not match RGB pair target frame",
                )
            )

        comparisons = (
            ("temporal_direction", "flow_direction", "flow direction"),
            ("coordinate_convention", "coordinate_convention", "coordinate convention"),
            ("units", "flow_units", "flow units"),
        )
        for validation_field, flow_field, description in comparisons:
            validation_value = validation.get(validation_field)
            flow_value = flow.get(flow_field)
            if (
                isinstance(validation_value, str)
                and isinstance(flow_value, str)
                and flow_value != "unresolved"
                and validation_value != flow_value
            ):
                issues.append(
                    ValidationIssue(
                        f"{path}/{validation_field}",
                        f"validation {description} does not match flow label",
                    )
                )

        scale = validation.get("scale")
        scale_status = scale.get("status") if isinstance(scale, Mapping) else None
        flow_scale_status = flow.get("flow_scale_status")
        if scale_status == "passed" and flow_scale_status != "validated":
            issues.append(
                ValidationIssue(
                    f"{path}/scale/status",
                    "passed validation scale requires flow_label.flow_scale_status 'validated'",
                )
            )
        if scale_status == "failed" and flow_scale_status not in {"invalid", "unresolved"}:
            issues.append(
                ValidationIssue(
                    f"{path}/scale/status",
                    "failed validation scale conflicts with flow_label.flow_scale_status",
                )
            )

        state = validation.get("validation_state")
        if state != "passed":
            continue

        if not isinstance(session_id, str):
            continue
        references = validation.get("reference_evidence")
        qualifying_evidence = False
        if isinstance(references, list):
            for evidence_index, evidence in enumerate(references):
                if not isinstance(evidence, Mapping):
                    continue
                evidence_ref = evidence.get("evidence_ref")
                evidence_role = evidence.get("role")
                method = evidence.get("method")
                method_text = method.casefold() if isinstance(method, str) else ""
                resolved = (
                    isinstance(evidence_ref, str)
                    and (
                        evidence_ref in payload_refs_by_session.get(session_id, set())
                        or evidence_ref in frame_refs_by_session.get(session_id, set())
                    )
                )
                if not resolved:
                    issues.append(
                        ValidationIssue(
                            f"{path}/reference_evidence/{evidence_index}/evidence_ref",
                            f"evidence reference {evidence_ref!r} does not resolve to a "
                            "frame or measurement payload in the same session",
                        )
                    )
                is_independent_role = evidence_role in {
                    "geometric_reference",
                    "independent_reference",
                }
                is_farneback = "farneback" in method_text
                if resolved and is_independent_role and not is_farneback:
                    qualifying_evidence = True

        if not qualifying_evidence:
            issues.append(
                ValidationIssue(
                    f"{path}/reference_evidence",
                    "passed validation requires a resolvable geometric or independent "
                    "reference; comparison-only or Farneback evidence is insufficient",
                )
            )

        if validation.get("approval_required") is True and (
            validation.get("review_status") != "approved"
            or not isinstance(validation.get("reviewer_ref"), str)
            or not validation.get("reviewer_ref", "").strip()
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/review_status",
                    "passed validation requiring approval must have approved review status "
                    "and a non-empty reviewer_ref",
                )
            )

        if (
            flow.get("flow_direction") == "unresolved"
            or flow.get("coordinate_convention") == "unresolved"
            or flow.get("flow_units") == "unresolved"
            or flow_scale_status != "validated"
            or flow.get("spatial_alignment_status") != "validated"
            or flow_start is None
            or flow_end is None
        ):
            issues.append(
                ValidationIssue(
                    f"/flow_labels",
                    f"flow label {flow_id!r} cannot be considered validated while "
                    "direction, convention, units, scale, alignment, or interval is unresolved",
                )
            )

    for index, flow in enumerate(flow_labels):
        if not isinstance(flow, Mapping):
            continue
        flow_id = flow.get("flow_id")
        record_ref = flow.get("validation_record_ref")
        accepted_id = flow.get("accepted_validation_record_id")
        flow_status = flow.get("flow_label_status")
        references = [
            ("validation_record_ref", record_ref),
            ("accepted_validation_record_id", accepted_id),
        ]
        for field, reference in references:
            if reference is None:
                continue
            validation = validations_by_id.get(reference) if isinstance(reference, str) else None
            if validation is None:
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/{field}",
                        f"unknown flow validation record reference {reference!r}",
                    )
                )
            elif validation.get("flow_label_id") != flow_id:
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/{field}",
                        "referenced validation record belongs to a different flow label",
                    )
                )
            elif field == "accepted_validation_record_id" and validation.get("validation_state") != "passed":
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/{field}",
                        "accepted validation record must have validation_state 'passed'",
                    )
                )

        if flow_status == "validated":
            if not isinstance(accepted_id, str):
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/accepted_validation_record_id",
                        "validated flow label requires an accepted validation record",
                    )
                )
                continue
            accepted = validations_by_id.get(accepted_id)
            if accepted is None:
                continue
            if accepted.get("validation_state") != "passed":
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/accepted_validation_record_id",
                        "validated flow label requires a passed validation record",
                    )
                )
            if record_ref is not None and record_ref != accepted_id:
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/validation_record_ref",
                        "validation_record_ref must match accepted_validation_record_id "
                        "when the flow label is validated",
                    )
                )
            if accepted.get("approval_required") is True and (
                accepted.get("review_status") != "approved"
                or not isinstance(accepted.get("reviewer_ref"), str)
                or not accepted.get("reviewer_ref", "").strip()
            ):
                issues.append(
                    ValidationIssue(
                        f"/flow_labels/{index}/accepted_validation_record_id",
                        "accepted validation requiring approval must be approved by a "
                        "non-empty reviewer reference",
                    )
                )

    return issues


def _v2_vehicle_state_and_assessment_issues(
    dataset: Mapping[str, Any],
) -> list[ValidationIssue]:
    """Validate embedded vehicle state and research-assessment evidence links."""
    issues: list[ValidationIssue] = []
    sessions = dataset.get("sessions")
    frames = dataset.get("frames")
    sessions = sessions if isinstance(sessions, list) else []
    frames = frames if isinstance(frames, list) else []
    sessions_by_id: dict[str, Mapping[str, Any]] = {}
    for session in sessions:
        if not isinstance(session, Mapping):
            continue
        session_id = session.get("session_id")
        if isinstance(session_id, str):
            sessions_by_id.setdefault(session_id, session)

    frame_by_key: dict[str, Mapping[str, Any]] = {}
    seen_frame_keys: dict[str, int] = {}
    seen_frame_identities: dict[tuple[str, int], int] = {}
    declared_vehicle_conventions: dict[tuple[str, str], tuple[str, int]] = {}
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            continue
        path = f"/frames/{index}"
        session_id = frame.get("session_id")
        frame_id = frame.get("frame_id")
        sequence_id = frame.get("sequence_id")
        frame_key = frame.get("frame_key")
        session = sessions_by_id.get(session_id) if isinstance(session_id, str) else None
        if session is None:
            issues.append(
                ValidationIssue(
                    f"{path}/session_id",
                    f"unknown vehicle-state session reference {session_id!r}",
                )
            )
        if (
            isinstance(frame_id, int)
            and not isinstance(frame_id, bool)
            and isinstance(session_id, str)
        ):
            identity = (session_id, frame_id)
            if identity in seen_frame_identities:
                issues.append(
                    ValidationIssue(
                        f"{path}/frame_id",
                        f"duplicate vehicle-state sample identity {identity!r}; "
                        f"first declared at /frames/{seen_frame_identities[identity]}",
                    )
                )
            else:
                seen_frame_identities[identity] = index
        if isinstance(frame_key, str):
            if frame_key in seen_frame_keys:
                issues.append(
                    ValidationIssue(
                        f"{path}/frame_key",
                        f"duplicate vehicle-state frame reference {frame_key!r}; "
                        f"first declared at /frames/{seen_frame_keys[frame_key]}",
                    )
                )
            else:
                seen_frame_keys[frame_key] = index
                frame_by_key[frame_key] = frame
        if session is not None:
            if isinstance(sequence_id, str):
                declared_sequences = session.get("sequence_ids")
                if isinstance(declared_sequences, list) and sequence_id not in declared_sequences:
                    issues.append(
                        ValidationIssue(
                            f"{path}/sequence_id",
                            f"sequence_id {sequence_id!r} is not declared by its session",
                        )
                    )
            if isinstance(frame_id, int) and not isinstance(frame_id, bool):
                start = session.get("simulation_start_frame_id")
                end = session.get("simulation_end_frame_id")
                if isinstance(start, int) and not isinstance(start, bool) and frame_id < start:
                    issues.append(
                        ValidationIssue(
                            f"{path}/frame_id",
                            "precedes the session simulation_start_frame_id",
                        )
                    )
                if isinstance(end, int) and not isinstance(end, bool) and frame_id > end:
                    issues.append(
                        ValidationIssue(
                            f"{path}/frame_id",
                            "exceeds the session inclusive simulation_end_frame_id",
                        )
                    )

        if (
            isinstance(frame_id, int)
            and not isinstance(frame_id, bool)
            and isinstance(session_id, str)
            and isinstance(sequence_id, str)
        ):
            expected_key = f"{session_id}/{sequence_id}/{frame_id}"
            if frame_key != expected_key:
                issues.append(
                    ValidationIssue(
                        f"{path}/frame_key",
                        f"must identify this vehicle-state sample as {expected_key!r}",
                    )
                )
        snapshot = frame.get("world_snapshot")
        if isinstance(snapshot, Mapping):
            if snapshot.get("frame_id") != frame_id:
                issues.append(
                    ValidationIssue(
                        f"{path}/world_snapshot/frame_id",
                        "must match the containing vehicle-state frame_id",
                    )
                )
            if snapshot.get("timestamp_s") != frame.get("timestamp_s"):
                issues.append(
                    ValidationIssue(
                        f"{path}/world_snapshot/timestamp_s",
                        "must match the containing vehicle-state timestamp_s",
                    )
                )

        vehicle_state = frame.get("vehicle_state")
        if not isinstance(vehicle_state, Mapping):
            continue
        for issue in _semantic_record_issues("vehicle_state", vehicle_state):
            issues.append(
                ValidationIssue(
                    f"{path}/vehicle_state{issue.path if issue.path != '/' else ''}",
                    issue.message,
                )
            )
        if isinstance(session_id, str):
            for field, convention_field in (
                ("acceleration", "coordinate_frame"),
                ("angular_velocity", "coordinate_frame"),
                ("angular_velocity", "units"),
            ):
                value = vehicle_state.get(field)
                convention = value.get(convention_field) if isinstance(value, Mapping) else None
                if not isinstance(convention, str):
                    continue
                key = (session_id, f"{field}.{convention_field}")
                previous = declared_vehicle_conventions.get(key)
                if previous is not None and previous[0] != convention:
                    issues.append(
                        ValidationIssue(
                            f"{path}/vehicle_state/{field}/{convention_field}",
                            f"must remain consistent within session {session_id!r}; "
                            f"first declared as {previous[0]!r} at /frames/{previous[1]}",
                        )
                    )
                else:
                    declared_vehicle_conventions[key] = (convention, index)

    evidence_by_ref: dict[str, list[tuple[str, str, Mapping[str, Any] | None]]] = defaultdict(list)

    def add_evidence_reference(
        reference: Any,
        session_id: Any,
        kind: str,
        frame: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(reference, str) and isinstance(session_id, str):
            evidence_by_ref[reference].append((session_id, kind, frame))

    for session_id in sessions_by_id:
        add_evidence_reference(session_id, session_id, "session")
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        frame_session_id = frame.get("session_id")
        add_evidence_reference(frame.get("frame_key"), frame_session_id, "frame", frame)
        measurements = frame.get("sensor_measurements")
        if isinstance(measurements, Mapping):
            for measurement in measurements.values():
                if not isinstance(measurement, Mapping):
                    continue
                add_evidence_reference(
                    measurement.get("raw_path"),
                    frame_session_id,
                    "payload",
                    frame,
                )
                add_evidence_reference(
                    measurement.get("observation_id"),
                    frame_session_id,
                    "measurement",
                    frame,
                )

    evidence_collections = (
        ("rgb_pairs", "pair_id", "session_id", "rgb_pair"),
        ("flow_labels", "flow_id", "session_id", "flow_label"),
        ("latency_experiments", "latency_experiment_id", "source_session_id", "latency_experiment"),
        ("sensor_schedules", "schedule_id", "session_id", "sensor_schedule"),
        ("callback_observations", "observation_id", "session_id", "callback_observation"),
        ("flow_validation_records", "validation_record_id", "session_id", "flow_validation_record"),
        ("session_events", "event_id", "session_id", "session_event"),
        ("session_finalizations", "finalization_id", "session_id", "session_finalization"),
        ("latency_delivery_observations", "delivery_observation_id", "session_id", "latency_delivery_observation"),
    )
    for collection_name, id_field, session_field, kind in evidence_collections:
        records = dataset.get(collection_name)
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, Mapping):
                continue
            owner_session = record.get(session_field)
            if collection_name == "flow_validation_records":
                flow_id = record.get("flow_label_id")
                flow_records = dataset.get("flow_labels")
                matching_flow = next(
                    (
                        flow for flow in flow_records
                        if isinstance(flow, Mapping) and flow.get("flow_id") == flow_id
                    ),
                    None,
                ) if isinstance(flow_records, list) else None
                owner_session = (
                    matching_flow.get("session_id")
                    if isinstance(matching_flow, Mapping)
                    else None
                )
            elif collection_name == "latency_delivery_observations":
                experiment_id = record.get("latency_experiment_id")
                experiments = dataset.get("latency_experiments")
                matching_experiment = next(
                    (
                        experiment for experiment in experiments
                        if isinstance(experiment, Mapping)
                        and experiment.get("latency_experiment_id") == experiment_id
                    ),
                    None,
                ) if isinstance(experiments, list) else None
                owner_session = (
                    matching_experiment.get("source_session_id")
                    if isinstance(matching_experiment, Mapping)
                    else None
                )
            add_evidence_reference(record.get(id_field), owner_session, kind)

    assessments = dataset.get("research_assessments")
    assessments = assessments if isinstance(assessments, list) else []
    seen_assessment_ids: dict[str, int] = {}
    for index, assessment in enumerate(assessments):
        if not isinstance(assessment, Mapping):
            continue
        path = f"/research_assessments/{index}"
        assessment_id = assessment.get("assessment_id")
        if isinstance(assessment_id, str):
            if assessment_id in seen_assessment_ids:
                issues.append(
                    ValidationIssue(
                        f"{path}/assessment_id",
                        f"duplicate assessment_id {assessment_id!r}; "
                        f"first declared at /research_assessments/"
                        f"{seen_assessment_ids[assessment_id]}",
                    )
                )
            else:
                seen_assessment_ids[assessment_id] = index

        session_id = assessment.get("session_id")
        if not isinstance(session_id, str) or session_id not in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"{path}/session_id",
                    f"unknown assessment session reference {session_id!r}",
                )
            )

        included_refs = assessment.get("included_refs")
        excluded_refs = assessment.get("excluded_refs")
        included_refs = included_refs if isinstance(included_refs, list) else []
        excluded_refs = excluded_refs if isinstance(excluded_refs, list) else []
        if assessment.get("assessment_status") == "suitable" and not included_refs:
            issues.append(
                ValidationIssue(
                    f"{path}/included_refs",
                    "a suitable assessment requires at least one included evidence reference",
                )
            )
        if set(item for item in included_refs if isinstance(item, str)) & set(
            item for item in excluded_refs if isinstance(item, str)
        ):
            issues.append(
                ValidationIssue(
                    path,
                    "an evidence reference cannot be both included and excluded",
                )
            )

        for field, references in (
            ("included_refs", included_refs),
            ("excluded_refs", excluded_refs),
        ):
            for ref_index, reference in enumerate(references):
                ref_path = f"{path}/{field}/{ref_index}"
                if not isinstance(reference, str):
                    continue
                matches = evidence_by_ref.get(reference, [])
                if not matches:
                    issues.append(
                        ValidationIssue(ref_path, f"unresolved evidence reference {reference!r}")
                    )
                    continue
                session_matches = [
                    match for match in matches if match[0] == session_id
                ]
                if not session_matches:
                    issues.append(
                        ValidationIssue(
                            ref_path,
                            f"evidence reference {reference!r} belongs to a different session",
                        )
                    )
                    continue
                if len(session_matches) > 1:
                    issues.append(
                        ValidationIssue(
                            ref_path,
                            f"evidence reference {reference!r} is ambiguous within the session",
                        )
                    )
                    continue
                _, kind, evidence_frame = session_matches[0]
                if (
                    assessment.get("assessment_status") == "suitable"
                    and kind in {"frame", "payload", "measurement"}
                    and evidence_frame is not None
                    and evidence_frame.get("quality_status") != "valid"
                ):
                    issues.append(
                        ValidationIssue(
                            ref_path,
                            "suitable assessment cannot use vehicle-state evidence from "
                            "a frame that is not marked valid",
                        )
                    )

    return issues


def _sample_reference_identity(reference: Mapping[str, Any]) -> tuple[str, str, str] | None:
    kind = reference.get("kind")
    session_id = reference.get("session_id")
    if kind == "frame":
        frame_ref = reference.get("frame_ref")
        if isinstance(session_id, str) and isinstance(frame_ref, str):
            return kind, session_id, frame_ref
    elif kind == "rgb_pair":
        pair_ref = reference.get("pair_ref")
        if isinstance(session_id, str) and isinstance(pair_ref, str):
            return kind, session_id, pair_ref
    return None


def _v2_latency_and_split_issues(
    dataset: Mapping[str, Any],
) -> list[ValidationIssue]:
    """Validate Stage 2D latency references and session-level split integrity."""
    issues: list[ValidationIssue] = []
    sessions = dataset.get("sessions")
    frames = dataset.get("frames")
    pairs = dataset.get("rgb_pairs")
    experiments = dataset.get("latency_experiments")
    deliveries = dataset.get("latency_delivery_observations")
    sessions = sessions if isinstance(sessions, list) else []
    frames = frames if isinstance(frames, list) else []
    pairs = pairs if isinstance(pairs, list) else []
    experiments = experiments if isinstance(experiments, list) else []
    deliveries = deliveries if isinstance(deliveries, list) else []

    sessions_by_id: dict[str, Mapping[str, Any]] = {}
    for index, session in enumerate(sessions):
        if not isinstance(session, Mapping):
            continue
        session_id = session.get("session_id")
        if not isinstance(session_id, str):
            continue
        if session_id in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"/sessions/{index}/session_id",
                    f"duplicate session_id {session_id!r}; split assignment is ambiguous",
                )
            )
        else:
            sessions_by_id[session_id] = session
        split = session.get("split")
        if split is not None and split not in {"train", "validation", "test"}:
            issues.append(
                ValidationIssue(
                    f"/sessions/{index}/split",
                    f"unsupported split assignment {split!r}",
                )
            )

    frames_by_key: dict[str, Mapping[str, Any]] = {}
    frames_by_session_id: dict[tuple[str, int], Mapping[str, Any]] = {}
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        frame_key = frame.get("frame_key")
        session_id = frame.get("session_id")
        frame_id = frame.get("frame_id")
        if isinstance(frame_key, str) and frame_key not in frames_by_key:
            frames_by_key[frame_key] = frame
        if (
            isinstance(session_id, str)
            and isinstance(frame_id, int)
            and not isinstance(frame_id, bool)
            and (session_id, frame_id) not in frames_by_session_id
        ):
            frames_by_session_id[(session_id, frame_id)] = frame

    pairs_by_id: dict[str, Mapping[str, Any]] = {}
    for pair in pairs:
        if not isinstance(pair, Mapping):
            continue
        pair_id = pair.get("pair_id")
        if isinstance(pair_id, str) and pair_id not in pairs_by_id:
            pairs_by_id[pair_id] = pair

    def resolve_sample_reference(
        reference: Any,
        path: str,
        expected_session_id: str | None = None,
    ) -> tuple[str, str, str] | None:
        if not isinstance(reference, Mapping):
            return None
        identity = _sample_reference_identity(reference)
        if identity is None:
            return None
        kind, session_id, sample_id = identity
        if session_id not in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"{path}/session_id",
                    f"unknown sample session {session_id!r}",
                )
            )
        if expected_session_id is not None and session_id != expected_session_id:
            issues.append(
                ValidationIssue(
                    f"{path}/session_id",
                    "sample belongs to a different session than its latency experiment",
                )
            )

        if kind == "frame":
            frame = frames_by_key.get(sample_id)
            if frame is None:
                issues.append(
                    ValidationIssue(
                        f"{path}/frame_ref",
                        f"unknown frame reference {sample_id!r}",
                    )
                )
            elif frame.get("session_id") != session_id:
                issues.append(
                    ValidationIssue(
                        f"{path}/frame_ref",
                        "frame reference belongs to a different session",
                    )
                )
        elif kind == "rgb_pair":
            pair = pairs_by_id.get(sample_id)
            if pair is None:
                issues.append(
                    ValidationIssue(
                        f"{path}/pair_ref",
                        f"unknown RGB pair reference {sample_id!r}",
                    )
                )
            elif pair.get("session_id") != session_id:
                issues.append(
                    ValidationIssue(
                        f"{path}/pair_ref",
                        "RGB pair reference belongs to a different session",
                    )
                )
            elif isinstance(pair.get("source_frame_id"), int) and isinstance(
                pair.get("target_frame_id"), int
            ):
                for boundary, frame_id, frame_ref in (
                    (
                        "source_frame_id",
                        pair["source_frame_id"],
                        pair.get("source_rgb_ref"),
                    ),
                    (
                        "target_frame_id",
                        pair["target_frame_id"],
                        pair.get("target_rgb_ref"),
                    ),
                ):
                    frame = frames_by_session_id.get((session_id, frame_id))
                    if frame is None:
                        issues.append(
                            ValidationIssue(
                                f"{path}/pair_ref",
                                f"RGB pair {boundary} {frame_id!r} is unresolved "
                                f"within session {session_id!r}",
                            )
                        )
                    elif not isinstance(frame_ref, str) or frame.get("frame_key") != frame_ref:
                        issues.append(
                            ValidationIssue(
                                f"{path}/pair_ref",
                                f"RGB pair {boundary} does not match its {boundary.replace('_frame_id', '_rgb_ref')}",
                            )
                        )
        return identity

    experiments_by_id: dict[str, Mapping[str, Any]] = {}
    seen_experiment_ids: dict[str, int] = {}
    experiment_samples: dict[str, set[tuple[str, str, str]]] = {}
    for index, experiment in enumerate(experiments):
        if not isinstance(experiment, Mapping):
            continue
        path = f"/latency_experiments/{index}"
        experiment_id = experiment.get("latency_experiment_id")
        if isinstance(experiment_id, str):
            if experiment_id in seen_experiment_ids:
                issues.append(
                    ValidationIssue(
                        f"{path}/latency_experiment_id",
                        f"duplicate latency_experiment_id {experiment_id!r}; "
                        f"first declared at /latency_experiments/"
                        f"{seen_experiment_ids[experiment_id]}",
                    )
                )
            else:
                seen_experiment_ids[experiment_id] = index
                experiments_by_id[experiment_id] = experiment

        source_session_id = experiment.get("source_session_id")
        source_session = sessions_by_id.get(source_session_id)
        if source_session is None:
            issues.append(
                ValidationIssue(
                    f"{path}/source_session_id",
                    f"unknown source session {source_session_id!r}",
                )
            )
        if experiment.get("vehicle_speed_source_session_ref") != source_session_id:
            issues.append(
                ValidationIssue(
                    f"{path}/vehicle_speed_source_session_ref",
                    "must reference the same physical source session as source_session_id",
                )
            )

        refs = experiment.get("source_sample_refs")
        resolved_samples: set[tuple[str, str, str]] = set()
        if isinstance(refs, list):
            for ref_index, reference in enumerate(refs):
                identity = resolve_sample_reference(
                    reference,
                    f"{path}/source_sample_refs/{ref_index}",
                    source_session_id if isinstance(source_session_id, str) else None,
                )
                if identity is not None:
                    resolved_samples.add(identity)
        if isinstance(experiment_id, str):
            experiment_samples[experiment_id] = resolved_samples

        inherited_split = experiment.get("inherited_split")
        source_split = source_session.get("split") if source_session else None
        if inherited_split is not None and inherited_split != source_split:
            issues.append(
                ValidationIssue(
                    f"{path}/inherited_split",
                    "must match the source session split",
                )
            )
        if (
            experiment.get("result_status") == "complete"
            and source_split is not None
            and inherited_split != source_split
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/inherited_split",
                    "a completed latency experiment must remain in its source session split",
                )
            )
        if (
            experiment.get("result_status") == "complete"
            and experiment.get("measured_latency_ms") is None
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/measured_latency_ms",
                    "a completed latency experiment requires a measured latency value",
                )
            )

    seen_delivery_ids: dict[str, int] = {}
    for index, delivery in enumerate(deliveries):
        if not isinstance(delivery, Mapping):
            continue
        path = f"/latency_delivery_observations/{index}"
        delivery_id = delivery.get("delivery_observation_id")
        if isinstance(delivery_id, str):
            if delivery_id in seen_delivery_ids:
                issues.append(
                    ValidationIssue(
                        f"{path}/delivery_observation_id",
                        f"duplicate delivery_observation_id {delivery_id!r}; "
                        f"first declared at /latency_delivery_observations/"
                        f"{seen_delivery_ids[delivery_id]}",
                    )
                )
            else:
                seen_delivery_ids[delivery_id] = index

        experiment_id = delivery.get("latency_experiment_id")
        experiment = experiments_by_id.get(experiment_id)
        if experiment is None:
            issues.append(
                ValidationIssue(
                    f"{path}/latency_experiment_id",
                    f"unknown latency experiment {experiment_id!r}",
                )
            )
        source_session_id = (
            experiment.get("source_session_id") if experiment is not None else None
        )
        identity = resolve_sample_reference(
            delivery.get("source_sample_ref"),
            f"{path}/source_sample_ref",
            source_session_id if isinstance(source_session_id, str) else None,
        )
        if (
            identity is not None
            and isinstance(experiment_id, str)
            and experiment is not None
            and identity not in experiment_samples.get(experiment_id, set())
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/source_sample_ref",
                    "sample reference is not included in the linked latency experiment",
                )
            )
        if (
            delivery.get("delivery_status") != "delivered"
            and delivery.get("measured_delivery_latency_ms") is not None
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/measured_delivery_latency_ms",
                    "only delivered observations may provide a completed delivery latency",
                )
            )

    return issues


def validate_split_manifest(
    manifest: Any,
    sessions: Sequence[Mapping[str, Any]],
) -> list[ValidationIssue]:
    """Validate a generated complete-session split manifest against session metadata."""
    issues: list[ValidationIssue] = []
    if not isinstance(manifest, Mapping):
        return [ValidationIssue("/", "split manifest must be an object")]
    if manifest.get("manifest_version") != SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                "/manifest_version",
                f"expected split manifest version {SCHEMA_VERSION!r}",
            )
        )
    if manifest.get("split_unit") != "complete_session":
        issues.append(
            ValidationIssue(
                "/split_unit",
                "split manifest must use the existing complete_session split unit",
            )
        )

    sessions_by_id: dict[str, Mapping[str, Any]] = {}
    for index, session in enumerate(sessions):
        if not isinstance(session, Mapping):
            issues.append(ValidationIssue(f"/sessions/{index}", "must be an object"))
            continue
        session_id = session.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            issues.append(
                ValidationIssue(f"/sessions/{index}/session_id", "must be a non-empty ID")
            )
            continue
        if session_id in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"/sessions/{index}/session_id",
                    f"duplicate session_id {session_id!r}; split assignment is ambiguous",
                )
            )
        else:
            sessions_by_id[session_id] = session

    assignments = manifest.get("assignments")
    if not isinstance(assignments, Mapping):
        issues.append(ValidationIssue("/assignments", "must be a session-to-split object"))
        assignments = {}
    valid_splits = {"train", "validation", "test"}
    observed_counts = {split: 0 for split in valid_splits}
    for session_id, split in assignments.items():
        if not isinstance(session_id, str) or session_id not in sessions_by_id:
            issues.append(
                ValidationIssue(
                    f"/assignments/{session_id}",
                    f"unknown session reference {session_id!r}",
                )
            )
            continue
        session = sessions_by_id[session_id]
        if split not in valid_splits:
            issues.append(
                ValidationIssue(
                    f"/assignments/{session_id}",
                    f"unsupported split {split!r}; expected train, validation, or test",
                )
            )
            continue
        observed_counts[split] += 1
        if session.get("status") != "complete":
            issues.append(
                ValidationIssue(
                    f"/assignments/{session_id}",
                    "only complete sessions may be assigned by the split manifest",
                )
            )
        if session.get("split") != split:
            issues.append(
                ValidationIssue(
                    f"/assignments/{session_id}",
                    f"manifest split {split!r} does not match session metadata "
                    f"split {session.get('split')!r}",
                )
            )

    for session_id, session in sessions_by_id.items():
        if session.get("status") == "complete" and session_id not in assignments:
            issues.append(
                ValidationIssue(
                    "/assignments",
                    f"missing split assignment for complete session {session_id!r}",
                )
            )
        split = session.get("split")
        if split is not None and split not in valid_splits:
            issues.append(
                ValidationIssue(
                    f"/sessions/{session_id}/split",
                    f"unsupported split assignment {split!r}",
                )
            )
        if session.get("status") != "complete" and split is not None:
            issues.append(
                ValidationIssue(
                    f"/sessions/{session_id}/split",
                    "only complete sessions may carry a split assignment",
                )
            )

    declared_counts = manifest.get("session_counts")
    if not isinstance(declared_counts, Mapping):
        issues.append(ValidationIssue("/session_counts", "must report counts by split"))
    else:
        for split, count in observed_counts.items():
            if declared_counts.get(split) != count:
                issues.append(
                    ValidationIssue(
                        f"/session_counts/{split}",
                        f"declared count {declared_counts.get(split)!r} "
                        f"does not match {count} assignments",
                    )
                )
    return issues


def validate_dataset_v2(dataset: Any) -> list[ValidationIssue]:
    """Validate a V2 dataset structurally and for cross-record integrity."""
    if not isinstance(dataset, Mapping):
        return [ValidationIssue("/", "V2 dataset must be an object")]

    manifest = dataset.get("dataset_manifest")
    if not isinstance(manifest, Mapping):
        return [
            ValidationIssue(
                "/dataset_manifest",
                "V2 dataset requires an object manifest with schema_version '2.0'",
            )
        ]
    version = manifest.get("schema_version")
    if version != SCHEMA_VERSION_V2:
        return [
            ValidationIssue(
                "/dataset_manifest/schema_version",
                f"unsupported V2 schema version {version!r}; expected '2.0'",
            )
        ]

    root = _load_schema_v2()
    validator = Draft202012Validator(root, format_checker=FormatChecker())
    issues = [
        ValidationIssue(_json_path(error.absolute_path), error.message)
        for error in validator.iter_errors(dataset)
    ]
    issues.extend(_non_finite_number_issues(dataset))
    issues.extend(_v2_sensor_schedule_and_callback_issues(dataset))
    issues.extend(_v2_session_finalization_issues(dataset))
    issues.extend(_v2_flow_validation_issues(dataset))
    issues.extend(_v2_latency_and_split_issues(dataset))
    issues.extend(_v2_vehicle_state_and_assessment_issues(dataset))
    return sorted(issues, key=lambda issue: (issue.path, issue.message))


def validate_final_dataset_v2(
    dataset: Any,
    split_manifest: Any = None,
) -> FinalDatasetValidationReport:
    """Run integrated V2 validation and report errors plus existing record states.

    The separate split manifest is optional because the V2 root schema does not
    contain one. Its integrity is checked when supplied. A valid result means
    metadata integrity checks passed; it is not a research-readiness judgment.
    """
    issues = validate_dataset_v2(dataset)
    unassessed_categories: tuple[str, ...] = ()
    if split_manifest is None:
        unassessed_categories = ("split_manifest",)
    else:
        sessions = dataset.get("sessions") if isinstance(dataset, Mapping) else None
        issues.extend(
            validate_split_manifest(
                split_manifest,
                sessions if isinstance(sessions, list) else [],
            )
        )
    issues.sort(key=lambda issue: (issue.path, issue.message))

    categories = {
        issue.path.split("/")[1]
        for issue in issues
        if issue.path.startswith("/") and len(issue.path.split("/")) > 1
    }
    if any(issue.path == "/" for issue in issues):
        categories.add("dataset")

    state_fields: list[RecordStateObservation] = []
    if isinstance(dataset, Mapping):
        for collection_name in V2_COLLECTION_TYPES:
            records = dataset.get(collection_name)
            if not isinstance(records, list):
                continue
            for index, record in enumerate(records):
                if not isinstance(record, Mapping):
                    continue
                record_path = f"/{collection_name}/{index}"
                for field, value in record.items():
                    if (
                        isinstance(field, str)
                        and (field.endswith("_status") or field in {"status", "validation_state", "technical_status"})
                        and isinstance(value, str)
                    ):
                        state_fields.append(
                            RecordStateObservation(
                                path=record_path,
                                field=field,
                                value=value,
                            )
                        )
                if collection_name == "session_finalizations":
                    checks = record.get("checks")
                    if isinstance(checks, list):
                        for check_index, check in enumerate(checks):
                            if isinstance(check, Mapping) and isinstance(
                                check.get("status"), str
                            ):
                                state_fields.append(
                                    RecordStateObservation(
                                        path=f"{record_path}/checks/{check_index}",
                                        field="status",
                                        value=check["status"],
                                    )
                                )

    return FinalDatasetValidationReport(
        result="invalid" if issues else "valid",
        failed_categories=tuple(sorted(categories)),
        issues=tuple(issues),
        record_states=tuple(
            sorted(state_fields, key=lambda item: (item.path, item.field, item.value))
        ),
        unassessed_categories=unassessed_categories,
    )


def validate_dataset_versioned(dataset: Any) -> list[ValidationIssue]:
    """Dispatch explicitly to V2 or the unchanged legacy V1 dataset validator.

    A dataset without a manifest follows V1 unless it contains V2-only
    collection names or a misplaced root-level version declaration, which is
    ambiguous and rejected instead of guessed.
    """
    if not isinstance(dataset, Mapping):
        return [ValidationIssue("/", "dataset must be an object")]

    if "dataset_manifest" not in dataset:
        if "schema_version" in dataset:
            return [
                ValidationIssue(
                    "/schema_version",
                    "dataset version must be declared in dataset_manifest; "
                    "refusing ambiguous dispatch",
                )
            ]
        v2_collections = sorted(V2_ONLY_COLLECTIONS.intersection(dataset))
        if v2_collections:
            return [
                ValidationIssue(
                    "/dataset_manifest",
                    "V2-only collections require an explicit dataset_manifest "
                    "with schema_version '2.0'; refusing ambiguous dispatch",
                )
            ]
        return validate_dataset(dataset)

    manifest = dataset.get("dataset_manifest")
    if not isinstance(manifest, Mapping):
        return [
            ValidationIssue(
                "/dataset_manifest",
                "must be an object containing schema_version",
            )
        ]
    version = manifest.get("schema_version")
    if version != SCHEMA_VERSION_V2:
        return [
            ValidationIssue(
                "/dataset_manifest/schema_version",
                f"unsupported or ambiguous dataset schema version {version!r}; "
                "the versioned dispatcher supports only '2.0' manifests",
            )
        ]
    return validate_dataset_v2(dataset)


def _frame_synchronization_issues(
    frame: Mapping[str, Any],
    session: Mapping[str, Any] | None,
    path: str,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    snapshot = frame.get("world_snapshot")
    if isinstance(snapshot, Mapping):
        if snapshot.get("frame_id") != frame.get("frame_id"):
            issues.append(
                ValidationIssue(f"{path}/world_snapshot/frame_id", "must match frame_id")
            )
        frame_time = frame.get("timestamp_s")
        snapshot_time = snapshot.get("timestamp_s")
        if (
            isinstance(frame_time, (int, float))
            and isinstance(snapshot_time, (int, float))
            and frame_time != snapshot_time
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/world_snapshot/timestamp_s",
                    "must exactly match timestamp_s",
                )
            )

    tolerance = 0.0
    inventory_by_id: dict[str, Mapping[str, Any]] = {}
    if session is not None:
        world_settings = session.get("world_settings")
        if isinstance(world_settings, Mapping):
            configured_tolerance = world_settings.get("timestamp_tolerance_seconds", 0.0)
            if isinstance(configured_tolerance, (int, float)) and not isinstance(
                configured_tolerance, bool
            ):
                tolerance = float(configured_tolerance)
        inventory = session.get("sensor_inventory")
        if isinstance(inventory, list):
            inventory_by_id = {
                sensor["sensor_id"]: sensor
                for sensor in inventory
                if isinstance(sensor, Mapping)
                and isinstance(sensor.get("sensor_id"), str)
            }
    measurements = frame.get("sensor_measurements")
    if not isinstance(measurements, Mapping):
        return issues
    quality_status = frame.get("quality_status")
    for sensor_name, measurement in measurements.items():
        if not isinstance(measurement, Mapping):
            continue
        measurement_status = measurement.get("measurement_status")
        measurement_path = f"{path}/sensor_measurements/{sensor_name}"
        if measurement_status != "captured":
            if quality_status == "valid":
                issues.append(
                    ValidationIssue(
                        measurement_path,
                        "a valid frame cannot contain a missing or invalid sensor measurement",
                    )
                )
            continue
        sensor_id = measurement.get("sensor_id")
        sensor_type = measurement.get("sensor_type")
        inventory_entry = inventory_by_id.get(sensor_id) if isinstance(sensor_id, str) else None
        if session is not None and inventory_entry is None:
            issues.append(
                ValidationIssue(
                    f"{measurement_path}/sensor_id",
                    f"sensor_id {sensor_id!r} is absent from the session sensor_inventory",
                )
            )
        elif inventory_entry is not None and inventory_entry.get("sensor_type") != sensor_type:
            issues.append(
                ValidationIssue(
                    f"{measurement_path}/sensor_type",
                    "does not match the sensor_type declared in session sensor_inventory",
                )
            )
        if sensor_name in CORE_CAMERA_MEASUREMENTS and sensor_type != sensor_name:
            issues.append(
                ValidationIssue(
                    f"{measurement_path}/sensor_type",
                    f"must be {sensor_name!r} for this core modality",
                )
            )
        if measurement.get("sync_status") == "exact":
            if measurement.get("measurement_frame_id") != frame.get("frame_id"):
                issues.append(
                    ValidationIssue(
                        f"{measurement_path}/measurement_frame_id",
                        "exactly synchronized sensor frame must match world frame_id",
                    )
                )
            sensor_time = measurement.get("measurement_timestamp_s")
            frame_time = frame.get("timestamp_s")
            if (
                isinstance(sensor_time, (int, float))
                and isinstance(frame_time, (int, float))
                and isinstance(tolerance, (int, float))
                and abs(sensor_time - frame_time) > tolerance
            ):
                issues.append(
                    ValidationIssue(
                        f"{measurement_path}/measurement_timestamp_s",
                        f"differs from world timestamp by more than {tolerance} seconds",
                    )
                )
    return issues


def _pair_reference_issues(
    pair: Mapping[str, Any],
    sessions: Mapping[str, Mapping[str, Any]],
    frames_by_key: Mapping[str, Mapping[str, Any]],
    frames_by_session_id: Mapping[tuple[str, int], Mapping[str, Any]],
    path: str,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    session_id = pair.get("session_id")
    sequence_id = pair.get("sequence_id")
    session = sessions.get(session_id) if isinstance(session_id, str) else None
    if session is not None:
        declared_sequences = session.get("sequence_ids")
        if isinstance(declared_sequences, list) and sequence_id not in declared_sequences:
            issues.append(
                ValidationIssue(
                    f"{path}/sequence_id",
                    f"sequence_id {sequence_id!r} is not declared by its session",
                )
            )
    source_id = pair.get("source_frame_id")
    target_id = pair.get("target_frame_id")
    source_time = pair.get("source_timestamp_s")
    target_time = pair.get("target_timestamp_s")
    delta = pair.get("delta_t_s")
    if isinstance(source_id, int) and isinstance(target_id, int) and target_id != source_id + 1:
        issues.append(
            ValidationIssue(
                f"{path}/target_frame_id",
                "must be the immediately following frame; neighboring-frame substitution is not allowed",
            )
        )
    if (
        isinstance(source_time, (int, float))
        and isinstance(target_time, (int, float))
        and isinstance(delta, (int, float))
        and not math.isclose(target_time - source_time, delta, rel_tol=0.0, abs_tol=1e-6)
    ):
        issues.append(
            ValidationIssue(
                f"{path}/delta_t_s",
                "must equal target_timestamp_s - source_timestamp_s",
            )
        )

    source_key = pair.get("source_rgb_ref")
    target_key = pair.get("target_rgb_ref")
    for label, frame_id, timestamp, frame_key in (
        ("source", source_id, source_time, source_key),
        ("target", target_id, target_time, target_key),
    ):
        frame = frames_by_key.get(frame_key) if isinstance(frame_key, str) else None
        if frame is None:
            issues.append(
                ValidationIssue(f"{path}/{label}_rgb_ref", "does not reference a known frame_key")
            )
            continue
        if (
            frame.get("session_id") != session_id
            or frame.get("sequence_id") != sequence_id
            or frame.get("frame_id") != frame_id
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/{label}_rgb_ref",
                    "referenced frame must match pair session, sequence, and frame ID",
                )
            )
        if frame.get("timestamp_s") != timestamp:
            issues.append(
                ValidationIssue(
                    f"{path}/{label}_timestamp_s",
                    "must exactly match the referenced frame timestamp",
                )
            )
        frame_measurements = frame.get("sensor_measurements")
        rgb = frame_measurements.get("rgb") if isinstance(frame_measurements, Mapping) else None
        if not isinstance(rgb, Mapping) or rgb.get("measurement_status") != "captured":
            issues.append(
                ValidationIssue(
                    f"{path}/{label}_rgb_ref",
                    "referenced RGB frame has no captured RGB measurement",
                )
            )
        elif pair.get("pair_status") == "valid":
            if frame.get("quality_status") != "valid":
                issues.append(
                    ValidationIssue(
                        f"{path}/{label}_rgb_ref",
                        "a valid pair cannot reference a frame that is not quality_status='valid'",
                    )
                )
            if rgb.get("sync_status") != "exact":
                issues.append(
                    ValidationIssue(
                        f"{path}/{label}_rgb_ref",
                        "a valid pair requires an exactly synchronized RGB measurement",
                    )
                )
    if session is not None and isinstance(source_time, (int, float)) and isinstance(target_time, (int, float)):
        world_settings = session.get("world_settings")
        if not isinstance(world_settings, Mapping):
            world_settings = {}
        fixed_delta = world_settings.get("fixed_delta_seconds")
        tolerance = world_settings.get("timestamp_tolerance_seconds", 0.0)
        if (
            isinstance(fixed_delta, (int, float))
            and isinstance(tolerance, (int, float))
            and abs((target_time - source_time) - fixed_delta) > tolerance
        ):
            issues.append(
                ValidationIssue(
                    f"{path}/delta_t_s",
                    "pair interval does not match the session fixed timestep",
                )
            )
    if isinstance(session_id, str) and isinstance(source_id, int):
        if (session_id, source_id) not in frames_by_session_id:
            issues.append(ValidationIssue(f"{path}/source_frame_id", "source frame is missing"))
    if isinstance(session_id, str) and isinstance(target_id, int):
        if (session_id, target_id) not in frames_by_session_id:
            issues.append(ValidationIssue(f"{path}/target_frame_id", "target frame is missing"))
    return issues


def _coverage_features(session: Mapping[str, Any]) -> set[str]:
    coverage = session.get("coverage_labels", {})
    observed = coverage.get("observed", {}) if isinstance(coverage, Mapping) else {}
    if not isinstance(observed, Mapping):
        return set()
    features: set[str] = set()
    for field in ("scenario_families", "scenario_variants", "measured_speed_bands"):
        values = observed.get(field, [])
        if isinstance(values, list):
            prefix = {
                "scenario_families": "scenario",
                "scenario_variants": "variant",
                "measured_speed_bands": "speed",
            }[field]
            features.update(f"{prefix}:{value}" for value in values if isinstance(value, str))
    return features


def _target_counts(session_count: int, ratios: Mapping[str, float]) -> dict[str, int]:
    if session_count < len(ratios):
        raise InsufficientSessionsError(
            f"Need at least {len(ratios)} complete sessions to populate every split; "
            f"found {session_count}"
        )
    quotas = {name: session_count * ratio for name, ratio in ratios.items()}
    counts = {name: int(math.floor(quota)) for name, quota in quotas.items()}
    left = session_count - sum(counts.values())
    order = sorted(
        ratios,
        key=lambda name: (-(quotas[name] - math.floor(quotas[name])), list(ratios).index(name)),
    )
    for name in order[:left]:
        counts[name] += 1
    while any(count == 0 for count in counts.values()):
        empty_split = next(name for name in ratios if counts[name] == 0)
        donor = max(
            (name for name in ratios if counts[name] > 1),
            key=lambda name: (counts[name] - quotas[name], counts[name], -list(ratios).index(name)),
        )
        counts[donor] -= 1
        counts[empty_split] += 1
    return counts


def generate_split_manifest(
    sessions: Sequence[Mapping[str, Any]],
    seed: int,
    ratios: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return a deterministic 70/15/15-style manifest assigning whole sessions.

    Only complete, schema-valid sessions are eligible. No frames or samples are
    accepted as split units. Coverage labels are balanced greedily where
    feasible and any remaining imbalance is reported in the manifest.
    """
    split_ratios = dict(ratios or DEFAULT_SPLIT_RATIOS)
    if set(split_ratios) != set(DEFAULT_SPLIT_RATIOS):
        raise ValueError("Split ratios must define train, validation, and test")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value <= 0
        for value in split_ratios.values()
    ):
        raise ValueError("Split ratios must be finite positive numbers")
    ratio_total = sum(float(value) for value in split_ratios.values())
    if not math.isclose(ratio_total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0; got {ratio_total}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Split seed must be an integer")

    complete: list[Mapping[str, Any]] = []
    excluded: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for index, session in enumerate(sessions):
        if not isinstance(session, Mapping):
            raise ValueError(f"Session entry {index} must be an object")
        session_id = session.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError(f"Session entry {index} has no valid session_id")
        if session_id in seen_ids:
            raise ValueError(f"Duplicate session_id {session_id!r}; refusing ambiguous split")
        seen_ids.add(session_id)
        if session.get("status") != "complete":
            excluded.append(
                {
                    "session_id": session_id,
                    "reason": f"status is {session.get('status')!r}, not 'complete'",
                }
            )
            continue
        record_issues = validate_record("session", session)
        if record_issues:
            detail = "; ".join(str(issue) for issue in record_issues[:5])
            raise ValueError(f"Complete session {session_id!r} is invalid: {detail}")
        complete.append(session)

    if len(complete) < len(split_ratios):
        raise InsufficientSessionsError(
            f"At least {len(split_ratios)} complete valid sessions are required "
            f"to populate all splits; found {len(complete)}. "
            f"Excluded non-complete sessions: {len(excluded)}"
        )

    target_session_counts = _target_counts(len(complete), split_ratios)
    split_names = list(split_ratios)
    sessions_by_id = {str(session["session_id"]): session for session in complete}
    features_by_id = {
        session_id: _coverage_features(session)
        for session_id, session in sessions_by_id.items()
    }
    total_feature_counts = Counter(
        feature
        for features in features_by_id.values()
        for feature in features
    )

    rng = random.Random(seed)
    shuffled_ids = sorted(sessions_by_id)
    rng.shuffle(shuffled_ids)
    random_rank = {session_id: rank for rank, session_id in enumerate(shuffled_ids)}
    ordered_ids = sorted(
        shuffled_ids,
        key=lambda session_id: (
            -sum(
                1.0 / total_feature_counts[feature]
                for feature in features_by_id[session_id]
                if total_feature_counts[feature]
            ),
            random_rank[session_id],
        ),
    )

    assignments: dict[str, str] = {}
    split_counts = {name: 0 for name in split_names}
    split_feature_counts = {name: Counter() for name in split_names}
    for session_id in ordered_ids:
        session_features = features_by_id[session_id]
        candidates = [
            name for name in split_names
            if split_counts[name] < target_session_counts[name]
        ]
        scored: list[tuple[float, float, str]] = []
        for split_name in candidates:
            ratio = float(split_ratios[split_name])
            current_size = split_counts[split_name]
            target_size = target_session_counts[split_name]
            size_delta = (
                ((current_size + 1 - target_size) ** 2 - (current_size - target_size) ** 2)
                / max(target_size, 1) ** 2
            )
            feature_delta = 0.0
            for feature in session_features:
                expected = total_feature_counts[feature] * ratio
                current = split_feature_counts[split_name][feature]
                feature_delta += (
                    ((current + 1 - expected) ** 2 - (current - expected) ** 2)
                    / max(expected, 1.0) ** 2
                )
            scored.append((size_delta * 2.0 + feature_delta, rng.random(), split_name))
        chosen = min(scored)[2]
        assignments[session_id] = chosen
        split_counts[chosen] += 1
        split_feature_counts[chosen].update(session_features)

    coverage: dict[str, Any] = {}
    shortfalls: list[str] = []
    for feature in sorted(total_feature_counts):
        total = total_feature_counts[feature]
        observed_counts = {
            split_name: split_feature_counts[split_name][feature]
            for split_name in split_names
        }
        expected_counts = {
            split_name: total * float(split_ratios[split_name])
            for split_name in split_names
        }
        coverage[feature] = {
            "total_sessions": total,
            "by_split": observed_counts,
            "expected_by_split": expected_counts,
        }
        for split_name in split_names:
            if expected_counts[split_name] >= 0.5 and observed_counts[split_name] == 0:
                shortfalls.append(
                    f"{feature} is absent from {split_name} "
                    f"(expected approximately {expected_counts[split_name]:.2f} sessions)"
                )

    return {
        "manifest_version": SCHEMA_VERSION,
        "split_unit": "complete_session",
        "seed": seed,
        "split_configuration": {
            "ratios": {name: float(value) for name, value in split_ratios.items()},
            "target_session_counts": target_session_counts,
            "algorithm": "seeded_greedy_scenario_speed_balance_v1",
        },
        "assignments": {session_id: assignments[session_id] for session_id in sorted(assignments)},
        "session_counts": {
            name: split_counts[name]
            for name in split_names
        },
        "coverage_report": {
            "by_label": coverage,
            "imbalance_detected": bool(shortfalls),
            "shortfalls": shortfalls,
        },
        "excluded_sessions": sorted(excluded, key=lambda item: item["session_id"]),
    }


def _read_sessions_jsonl(path: Path) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a session object at {path}:{line_number}")
            sessions.append(value)
    return sessions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        sessions = _read_sessions_jsonl(args.sessions_jsonl)
        manifest = generate_split_manifest(sessions, seed=args.seed)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Split manifest generation failed: {exc}", file=sys.stderr)
        return 2
    print(
        "Split manifest created: "
        + ", ".join(f"{name}={count}" for name, count in manifest["session_counts"].items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
