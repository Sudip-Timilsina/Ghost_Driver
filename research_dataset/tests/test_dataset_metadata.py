"""Offline tests for proposed dataset metadata and session splits.

These fixtures are synthetic unit-test objects, not collected CARLA data.
"""

from __future__ import annotations

import copy
import json
import uuid

import pytest
from jsonschema import Draft202012Validator

from research_dataset.tools.dataset_metadata import (
    InsufficientSessionsError,
    SCHEMA_PATH_V2,
    generate_split_manifest,
    validate_dataset,
    validate_dataset_v2,
    validate_dataset_versioned,
    validate_final_dataset_v2,
    validate_record,
    validate_record_v2,
    validate_split_manifest,
)
from research_dataset.tools.v3b_to_v2_adapter import adapt_v3b_metadata


def _session(session_number: int, status: str = "complete") -> dict:
    session_id = str(uuid.UUID(int=session_number))
    empty_transform = {
        "location_m": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    }
    sensor_names = (
        "rgb",
        "optical_flow",
        "depth",
        "semantic_segmentation",
    )
    return {
        "schema_version": "1.0",
        "dataset_release": "proposed-v1",
        "session_id": session_id,
        "sequence_ids": ["sequence-1"],
        "started_at_utc": "2026-01-01T00:00:00Z",
        "ended_at_utc": "2026-01-01T00:01:00Z",
        "status": status,
        "status_reasons": [] if status == "complete" else ["synthetic incomplete fixture"],
        "carla_client_version": "0.9.16",
        "carla_server_version": "0.9.16",
        "map_name": "map-pending-verification",
        "world_settings": {
            "synchronous_mode": True,
            "fixed_delta_seconds": 0.05,
            "capture_frequency_hz": 20,
            "timestamp_tolerance_seconds": 1e-6,
            "substepping": {
                "enabled": True,
                "max_substep_delta_time_s": 0.01,
                "max_substeps": 10,
            },
        },
        "scenario_environment": {
            "scenario_family": "urban",
            "scenario_variant": "fixture",
            "scenario_phase": "straight",
            "event_labels": [],
            "route_id": "route-pending-verification",
            "map_name": "map-pending-verification",
            "road_surface": "unknown",
            "weather_parameters": {
                "cloudiness_pct": 20,
                "precipitation_pct": 0,
                "precipitation_deposits_pct": 0,
                "wind_intensity_pct": 0,
                "sun_azimuth_deg": 180,
                "sun_altitude_deg": 45,
                "fog_density_pct": 0,
                "fog_distance_m": 1000,
                "wetness_pct": 0,
            },
            "lighting_profile": None,
            "actor_states": [],
            "scenario_seed": 1,
            "custom_assets": [],
        },
        "sensor_inventory": [
            {
                "sensor_id": f"sensor-{name}",
                "sensor_type": name,
                "blueprint_id": f"sensor.camera.{name}",
                "attributes": {"sensor_tick": 0.05},
                "expected_frequency_hz": 20,
                "width_px": 1280,
                "height_px": 720,
                "fov_horizontal_deg": 90,
                "intrinsics": [[1, 0, 640], [0, 1, 360], [0, 0, 1]],
                "distortion": {},
                "sensor_to_vehicle_transform": empty_transform,
                "calibration_id": f"calibration-{name}",
            }
            for name in sensor_names
        ],
        "traffic_manager": None,
        "scenario_seed": 1,
        "split": None,
        "asset_and_script_versions": [],
        "coverage_labels": {
            "planned": {"scenario_families": ["urban"]},
            "observed": {
                "scenario_families": ["urban"],
                "scenario_variants": ["urban-straight"],
                "measured_speed_bands": ["urban"],
            },
        },
    }


def _frame(session: dict, frame_id: int, timestamp: float) -> dict:
    transform = {
        "location_m": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    }
    measurements = {}
    for name in ("rgb", "optical_flow", "depth", "semantic_segmentation"):
        measurements[name] = {
            "sensor_id": f"sensor-{name}",
            "sensor_type": name,
            "measurement_status": "captured",
            "measurement_frame_id": frame_id,
            "measurement_timestamp_s": timestamp,
            "sensor_transform": transform,
            "raw_path": f"{name}/frame_{frame_id:08d}.raw",
            "encoding": "synthetic-test-bytes",
            "shape": [720, 1280, 4],
            "dtype": "uint8",
            "byte_count": 4,
            "sha256": "a" * 64,
            "sync_status": "exact",
            "quality_issues": [],
        }
    return {
        "frame_key": f"{session['session_id']}/sequence-1/{frame_id}",
        "session_id": session["session_id"],
        "sequence_id": "sequence-1",
        "frame_id": frame_id,
        "timestamp_s": timestamp,
        "world_snapshot": {"frame_id": frame_id, "timestamp_s": timestamp},
        "vehicle_state": {
            "actor_id": 1,
            "blueprint_id": "vehicle.fixture",
            "world_transform": transform,
            "velocity_world_mps": {"x": 5.0, "y": 0.0, "z": 0.0},
            "measured_speed_mps": 5.0,
            "measured_speed_kmh": 18.0,
            "signed_longitudinal_speed_mps": 5.0,
            "commanded_speed_mps": 6.0,
            "control_command": {"throttle": 0.2},
            "control_source": "synthetic-test",
        },
        "scenario_environment": copy.deepcopy(session["scenario_environment"]),
        "sensor_measurements": measurements,
        "quality_status": "valid",
        "quality_issues": [],
    }


def _unresolved_flow(session: dict, frame_id: int, timestamp: float) -> dict:
    return {
        "flow_id": f"flow-{session['session_id']}-{frame_id}",
        "session_id": session["session_id"],
        "sequence_id": "sequence-1",
        "measurement_frame_id": frame_id,
        "measurement_timestamp_s": timestamp,
        "interval_start_frame_id": None,
        "interval_end_frame_id": None,
        "flow_label_status": "unresolved",
        "flow_direction": "unresolved",
        "coordinate_convention": "unresolved",
        "flow_units": "unresolved",
        "flow_timebase": "unresolved",
        "flow_scale_status": "unresolved",
        "spatial_alignment_status": "unresolved",
        "raw_data_ref": f"optical_flow/frame_{frame_id:08d}.raw",
        "raw_dtype": None,
        "raw_shape": None,
        "raw_channel_order": None,
        "derived_data_ref": None,
        "validity_mask_ref": None,
        "invalid_pixel_policy": "unresolved",
        "validation_record_ref": None,
    }


def _valid_dataset() -> dict:
    session = _session(1)
    first = _frame(session, 100, 5.0)
    second = _frame(session, 101, 5.05)
    flow = _unresolved_flow(session, 100, 5.0)
    pair = {
        "pair_id": "pair-100-101",
        "session_id": session["session_id"],
        "sequence_id": "sequence-1",
        "source_frame_id": 100,
        "target_frame_id": 101,
        "source_timestamp_s": 5.0,
        "target_timestamp_s": 5.05,
        "delta_t_s": 0.05,
        "source_rgb_ref": first["frame_key"],
        "target_rgb_ref": second["frame_key"],
        "flow_label_ref": flow["flow_id"],
        "pair_status": "valid",
        "pair_issues": [],
    }
    return {
        "sessions": [session],
        "frames": [first, second],
        "rgb_pairs": [pair],
        "flow_labels": [flow],
        "latency_experiments": [],
    }


def test_valid_metadata_keeps_commanded_and_measured_speed_separate() -> None:
    dataset = _valid_dataset()

    assert validate_dataset(dataset) == []
    vehicle = dataset["frames"][0]["vehicle_state"]
    assert vehicle["measured_speed_mps"] == 5.0
    assert vehicle["commanded_speed_mps"] == 6.0
    assert dataset["flow_labels"][0]["flow_label_status"] == "unresolved"


def test_record_validation_reports_missing_fields_and_invalid_types() -> None:
    issues = validate_record(
        "vehicle_state",
        {
            "actor_id": "not-an-integer",
            "measured_speed_mps": -1,
            "measured_speed_kmh": 3,
        },
    )

    messages = " ".join(str(issue) for issue in issues)
    assert "required property" in messages
    assert "not of type" in messages
    assert "less than the minimum" in messages


def test_record_validation_rejects_non_finite_values() -> None:
    issues = validate_record(
        "vehicle_state",
        {
            "actor_id": 1,
            "blueprint_id": "vehicle.fixture",
            "world_transform": {
                "location_m": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
            },
            "velocity_world_mps": {"x": float("inf"), "y": 0.0, "z": 0.0},
            "measured_speed_mps": 0.0,
            "measured_speed_kmh": 0.0,
            "commanded_speed_mps": None,
            "control_command": None,
            "control_source": None,
        },
    )

    assert any("finite JSON number" in issue.message for issue in issues)


def test_dataset_validation_rejects_duplicate_frame_ids_within_session() -> None:
    dataset = _valid_dataset()
    duplicate = copy.deepcopy(dataset["frames"][0])
    duplicate["frame_key"] = "duplicate-key"
    dataset["frames"].append(duplicate)

    issues = validate_dataset(dataset)

    assert any("duplicate frame_id 100" in issue.message for issue in issues)


def test_dataset_validation_rejects_undeclared_sequence_ids() -> None:
    dataset = _valid_dataset()
    dataset["frames"][0]["sequence_id"] = "undeclared-sequence"

    issues = validate_dataset(dataset)

    assert any("is not declared by its session" in issue.message for issue in issues)


def test_dataset_validation_rejects_wrong_rgb_pair_ordering() -> None:
    dataset = _valid_dataset()
    dataset["rgb_pairs"][0]["target_frame_id"] = 102

    issues = validate_dataset(dataset)

    assert any("immediately following frame" in issue.message for issue in issues)
    assert any("referenced frame must match" in issue.message for issue in issues)


def test_dataset_validation_rejects_sensor_frame_and_timestamp_mismatch() -> None:
    dataset = _valid_dataset()
    measurement = dataset["frames"][0]["sensor_measurements"]["rgb"]
    measurement["measurement_frame_id"] = 99
    measurement["measurement_timestamp_s"] = 5.01

    issues = validate_dataset(dataset)

    assert any("must match world frame_id" in issue.message for issue in issues)
    assert any("differs from world timestamp" in issue.message for issue in issues)


def test_dataset_validation_matches_frame_sensor_to_session_inventory() -> None:
    dataset = _valid_dataset()
    dataset["frames"][0]["sensor_measurements"]["rgb"]["sensor_id"] = "unlisted-rgb"
    dataset["frames"][1]["sensor_measurements"]["rgb"]["sensor_type"] = "depth"

    issues = validate_dataset(dataset)

    assert any("absent from the session sensor_inventory" in issue.message for issue in issues)
    assert any("must be 'rgb'" in issue.message for issue in issues)


def test_dataset_validation_rejects_flow_without_matching_optical_measurement() -> None:
    dataset = _valid_dataset()
    measurement = dataset["frames"][0]["sensor_measurements"]["optical_flow"]
    measurement["measurement_status"] = "missing"
    measurement["measurement_frame_id"] = None
    measurement["measurement_timestamp_s"] = None
    measurement["raw_path"] = None

    issues = validate_dataset(dataset)

    assert any(
        "corresponding optical-flow sensor measurement is not captured" in issue.message
        for issue in issues
    )


def test_unresolved_flow_cannot_be_claimed_as_forward_validated_ground_truth() -> None:
    dataset = _valid_dataset()
    flow = dataset["flow_labels"][0]
    flow.update(
        flow_label_status="validated",
        flow_direction="source_to_target",
        coordinate_convention="image_uv_right_down",
        flow_units="pixels_per_interval",
        flow_timebase="per_capture",
        flow_scale_status="validated",
        spatial_alignment_status="validated",
    )

    issues = validate_record("flow_label", flow)

    assert any("validation_record_ref" in str(issue) for issue in issues)
    assert any("derived_data_ref" in str(issue) for issue in issues)


def test_split_generator_is_deterministic_and_assigns_complete_sessions_once() -> None:
    sessions = [_session(index) for index in range(1, 21)]

    first = generate_split_manifest(sessions, seed=231)
    second = generate_split_manifest(list(reversed(sessions)), seed=231)

    assert first == second
    assert set(first["assignments"]) == {session["session_id"] for session in sessions}
    assert len(first["assignments"]) == len(set(first["assignments"]))
    assert set(first["session_counts"]) == {"train", "validation", "test"}
    assert first["split_configuration"]["target_session_counts"] == {
        "train": 14,
        "validation": 3,
        "test": 3,
    }
    assert set(first["assignments"].values()) == {"train", "validation", "test"}
    assert "imbalance_detected" in first["coverage_report"]


def test_split_generator_rejects_duplicate_sessions() -> None:
    session = _session(1)

    with pytest.raises(ValueError, match="Duplicate session_id"):
        generate_split_manifest([session, copy.deepcopy(session), _session(2), _session(3)], seed=1)


def test_split_generator_excludes_incomplete_sessions_and_requires_three_complete() -> None:
    complete = [_session(1), _session(2)]
    incomplete = _session(3, status="incomplete")

    with pytest.raises(InsufficientSessionsError, match="found 2"):
        generate_split_manifest([*complete, incomplete], seed=9)


def _minimal_v2_dataset() -> dict:
    return {
        "dataset_manifest": {
            "schema_version": "2.0",
            "dataset_release": "synthetic-v2",
            "created_at_utc": "2026-01-01T00:00:00Z",
            "release_metadata": {},
        },
        "sessions": [],
        "frames": [],
        "rgb_pairs": [],
        "flow_labels": [],
        "latency_experiments": [],
        "sensor_schedules": [],
        "callback_observations": [],
        "flow_validation_records": [],
        "session_events": [],
        "session_finalizations": [],
        "research_assessments": [],
        "latency_delivery_observations": [],
    }


def test_minimal_v2_dataset_passes_structural_validation() -> None:
    assert validate_dataset_v2(_minimal_v2_dataset()) == []
    assert validate_dataset_versioned(_minimal_v2_dataset()) == []


def test_v2_dataset_without_manifest_is_rejected_by_dispatcher() -> None:
    dataset = _minimal_v2_dataset()
    del dataset["dataset_manifest"]

    issues = validate_dataset_versioned(dataset)

    assert any(issue.path == "/dataset_manifest" for issue in issues)
    assert any("explicit dataset_manifest" in issue.message for issue in issues)


def test_v2_validator_rejects_missing_manifest() -> None:
    issues = validate_dataset_v2({"sessions": []})

    assert any(issue.path == "/dataset_manifest" for issue in issues)


def test_versioned_dispatch_rejects_unsupported_manifest_version() -> None:
    dataset = _minimal_v2_dataset()
    dataset["dataset_manifest"]["schema_version"] = "3.0"

    issues = validate_dataset_versioned(dataset)

    assert any(issue.path == "/dataset_manifest/schema_version" for issue in issues)
    assert any("supports only '2.0'" in issue.message for issue in issues)


def test_v2_structural_validation_rejects_incorrect_collection_type() -> None:
    dataset = _minimal_v2_dataset()
    dataset["sensor_schedules"] = {}

    issues = validate_dataset_v2(dataset)

    assert any(issue.path == "/sensor_schedules" for issue in issues)


def test_v2_session_rejects_non_v2_schema_version() -> None:
    issues = validate_record_v2("session", {"schema_version": "1.0"})

    assert any(
        issue.path == "/schema_version" and "2.0" in issue.message
        for issue in issues
    )


def test_legacy_v1_dataset_uses_v1_public_validators() -> None:
    dataset = _valid_dataset()

    assert validate_record("flow_label", dataset["flow_labels"][0]) == []
    assert validate_dataset(dataset) == []
    assert validate_dataset_versioned(dataset) == validate_dataset(dataset)
    assert any(
        issue.path == "/dataset_manifest"
        for issue in validate_dataset_v2(dataset)
    )


def test_v2_schema_is_valid_draft_2020_12() -> None:
    schema = json.loads(SCHEMA_PATH_V2.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)


def _latency_experiment(requested_latency_ms: float) -> dict:
    session_id = "550e8400-e29b-41d4-a716-446655440000"
    return {
        "latency_experiment_id": "latency-synthetic",
        "source_session_id": session_id,
        "source_sample_refs": [
            {
                "kind": "rgb_pair",
                "session_id": session_id,
                "frame_ref": None,
                "pair_ref": "pair-100-101",
            }
        ],
        "replay_id": "replay-synthetic",
        "requested_latency_ms": requested_latency_ms,
        "measured_latency_ms": None,
        "latency_direction": "sensor_to_control",
        "injection_point": "network_boundary",
        "jitter_ms": None,
        "packet_loss_fraction": None,
        "configured_jitter_ms": None,
        "configured_packet_loss_fraction": None,
        "reordering_policy": "preserve_source_order",
        "replay_seed": 123,
        "vehicle_speed_source_session_ref": session_id,
        "inherited_split": None,
        "result_status": "incomplete",
    }


@pytest.mark.parametrize("latency_ms", [200, 350])
def test_v2_requested_latency_accepts_nonnegative_numeric_values(latency_ms: float) -> None:
    assert validate_record_v2("latency_experiment", _latency_experiment(latency_ms)) == []


def test_v2_requested_latency_rejects_negative_value() -> None:
    issues = validate_record_v2("latency_experiment", _latency_experiment(-1))

    assert any(issue.path == "/requested_latency_ms" for issue in issues)


def _flow_validation_record(
    *,
    approval_required: bool,
    reviewer_ref: str | None,
) -> dict:
    if approval_required:
        validation_state = "passed"
        review_status = "approved"
    else:
        validation_state = "pending"
        review_status = "not_required"

    return {
        "validation_record_id": "flow-validation-synthetic",
        "flow_label_id": "flow-synthetic",
        "rgb_pair_ref": "pair-100-101",
        "validation_state": validation_state,
        "validation_method": "synthetic-method",
        "method_version": "1",
        "criteria_snapshot": {
            "criteria_id": "synthetic-criteria",
            "criteria_version": "1",
            "required_metrics": ["synthetic_metric"] if approval_required else [],
            "acceptance_rules": [
                {
                    "metric_name": "synthetic_metric",
                    "rule": {"documented": True},
                }
            ] if approval_required else [],
        },
        "interval_start_frame_id": 100,
        "interval_end_frame_id": 101,
        "temporal_direction": "source_to_target",
        "coordinate_convention": "vx_vy",
        "units": "pixels_per_interval",
        "scale": {
            "status": "passed" if approval_required else "pending",
            "value": 1.0 if approval_required else None,
            "unit": "pixels" if approval_required else None,
        },
        "reference_evidence": [
            {
                "evidence_id": "synthetic-evidence",
                "role": "independent_reference",
                "method": "synthetic-comparison",
                "method_version": "1",
                "evidence_ref": "synthetic/evidence.raw",
                "sha256": None,
            }
        ] if approval_required else [],
        "metrics": [
            {
                "metric_name": "synthetic_metric",
                "value": 0.0,
                "units": "dimensionless",
                "criterion_ref": "synthetic-criteria",
            }
        ] if approval_required else [],
        "limitations": ["Synthetic structural fixture"],
        "approval_required": approval_required,
        "review_status": review_status,
        "reviewer_ref": reviewer_ref,
    }


def test_v2_approval_required_record_requires_reviewer_identity() -> None:
    issues = validate_record_v2(
        "flow_validation_record",
        _flow_validation_record(approval_required=True, reviewer_ref=None),
    )

    assert any(issue.path == "/reviewer_ref" for issue in issues)


def test_v2_approval_required_record_accepts_reviewer_identity() -> None:
    record = _flow_validation_record(
        approval_required=True,
        reviewer_ref="reviewer-synthetic",
    )

    assert validate_record_v2("flow_validation_record", record) == []


def test_v2_record_without_approval_needs_no_reviewer_identity() -> None:
    record = _flow_validation_record(
        approval_required=False,
        reviewer_ref=None,
    )

    assert validate_record_v2("flow_validation_record", record) == []


def test_versioned_dispatch_rejects_malformed_manifest() -> None:
    dataset = _minimal_v2_dataset()
    dataset["dataset_manifest"] = "2.0"

    issues = validate_dataset_versioned(dataset)

    assert any(issue.path == "/dataset_manifest" for issue in issues)


def test_versioned_dispatch_rejects_manifest_missing_required_metadata() -> None:
    dataset = _minimal_v2_dataset()
    dataset["dataset_manifest"] = {"schema_version": "2.0"}

    issues = validate_dataset_v2(dataset)

    assert any(issue.path == "/dataset_manifest" for issue in issues)
    assert any("dataset_release" in issue.message for issue in issues)
    assert any("created_at_utc" in issue.message for issue in issues)
    assert any("release_metadata" in issue.message for issue in issues)


def test_versioned_dispatch_rejects_root_level_schema_version_without_manifest() -> None:
    dataset = _minimal_v2_dataset()
    del dataset["dataset_manifest"]
    dataset["schema_version"] = "2.0"

    issues = validate_dataset_versioned(dataset)

    assert any(issue.path == "/schema_version" for issue in issues)
    assert any("dataset_manifest" in issue.message for issue in issues)


def test_versioned_dispatch_rejects_nested_v2_session_with_wrong_schema_version() -> None:
    dataset = _minimal_v2_dataset()
    dataset["sessions"] = [{"schema_version": "1.0"}]

    issues = validate_dataset_versioned(dataset)

    assert any(
        issue.path == "/sessions/0/schema_version" and "2.0" in issue.message
        for issue in issues
    )


def _v2_stage2_session(sensor_type: str = "rgb", sensor_id: str = "sensor-rgb") -> dict:
    session_id = "550e8400-e29b-41d4-a716-446655440000"
    empty_transform = {
        "location_m": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    }
    weather = {
        "cloudiness_pct": 0,
        "precipitation_pct": 0,
        "precipitation_deposits_pct": 0,
        "wind_intensity_pct": 0,
        "sun_azimuth_deg": 180,
        "sun_altitude_deg": 45,
        "fog_density_pct": 0,
        "fog_distance_m": 1000,
        "wetness_pct": 0,
    }
    return {
        "schema_version": "2.0",
        "dataset_release": "synthetic-v2",
        "session_id": session_id,
        "sequence_ids": ["sequence-1"],
        "started_at_utc": "2026-01-01T00:00:00Z",
        "ended_at_utc": None,
        "status": "running",
        "status_reasons": [],
        "carla_client_version": "0.9.16",
        "carla_server_version": "0.9.16",
        "map_name": "Town10HD",
        "world_settings": {
            "synchronous_mode": True,
            "fixed_delta_seconds": 0.05,
            "capture_frequency_hz": 20,
            "timestamp_tolerance_seconds": 0.001,
            "substepping": {
                "enabled": True,
                "max_substep_delta_time_s": 0.01,
                "max_substeps": 10,
            },
        },
        "scenario_environment": {
            "scenario_family": "urban",
            "scenario_variant": "straight",
            "scenario_phase": "straight",
            "event_labels": [],
            "route_id": "route-1",
            "map_name": "Town10HD",
            "road_surface": "dry",
            "weather_parameters": weather,
            "lighting_profile": None,
            "actor_states": [],
            "scenario_seed": 1,
            "custom_assets": [],
        },
        "sensor_inventory": [
            {
                "sensor_id": sensor_id,
                "sensor_type": sensor_type,
                "blueprint_id": f"sensor.synthetic.{sensor_type}",
                "attributes": {"sensor_tick": 0.05},
                "expected_frequency_hz": 20,
                "width_px": 1280 if sensor_type == "rgb" else None,
                "height_px": 720 if sensor_type == "rgb" else None,
                "fov_horizontal_deg": 90 if sensor_type == "rgb" else None,
                "intrinsics": None,
                "distortion": None,
                "sensor_to_vehicle_transform": empty_transform,
                "calibration_id": None,
            }
        ],
        "traffic_manager": None,
        "scenario_seed": 1,
        "split": None,
        "asset_and_script_versions": [],
        "coverage_labels": {
            "planned": {},
            "observed": {
                "scenario_families": ["urban"],
                "scenario_variants": ["straight"],
                "measured_speed_bands": [],
            },
        },
        "simulation_start_frame_id": 100,
        "simulation_end_frame_id": None,
        "simulation_start_timestamp_s": 5.0,
        "simulation_end_timestamp_s": None,
        "vehicle_configuration": {
            "blueprint_id": "vehicle.synthetic",
            "attributes": {},
        },
        "collection_software_version": "synthetic-1",
        "configuration_version": "synthetic-1",
        "target_speed_profile": {
            "mode": "not_applicable",
            "segments": [],
            "reason": None,
        },
        "validation_policy": {
            "policy_id": "synthetic-policy",
            "version": "1",
            "vehicle_speed_consistency": {
                "status": "not_assessed",
                "absolute_tolerance_mps": None,
                "relative_tolerance": None,
                "not_assessed_reason": "Synthetic fixture",
            },
        },
        "current_finalization_id": None,
    }


def _v2_stage2_epoch(
    *,
    epoch_id: str = "epoch-rgb-1",
    start: int = 100,
    end: int | None = 200,
    rule: dict | None = None,
    sensor_tick_status: str = "configured",
    sensor_tick_s: float | None = 0.05,
) -> dict:
    if rule is None:
        rule = {"kind": "every_n_world_frames", "period_frames": 2, "phase_origin_frame_id": 100}
    return {
        "epoch_id": epoch_id,
        "start_frame_id": start,
        "end_frame_id_exclusive": end,
        "configuration": {
            "blueprint_id": "sensor.synthetic.rgb",
            "attributes": {"sensor_tick": 0.05},
            "calibration_id": None,
        },
        "sensor_tick_s": sensor_tick_s,
        "sensor_tick_status": sensor_tick_status,
        "expected_frequency_hz": 20,
        "expected_frame_rule": rule,
        "synchronization_requirements": {
            "policy": "exact_frame",
            "tolerance_policy_ref": None,
        },
        "epoch_reason": {
            "kind": "initial_configuration",
            "detail": "Synthetic fixture",
        },
        "schedule_validation_status": "not_assessed",
    }


def _v2_stage2_schedule(
    *,
    schedule_id: str = "schedule-rgb",
    sensor_id: str = "sensor-rgb",
    sensor_type: str = "rgb",
    selection_status: str = "selected",
    enabled_status: str = "enabled",
    epochs: list[dict] | None = None,
) -> dict:
    if epochs is None:
        epochs = [_v2_stage2_epoch()]
    return {
        "sensor_schedule_id": schedule_id,
        "session_id": "550e8400-e29b-41d4-a716-446655440000",
        "sensor_id": sensor_id,
        "sensor_type": sensor_type,
        "selection_status": selection_status,
        "enabled_status": enabled_status,
        "epochs": epochs,
    }


def _v2_stage2_callback(
    *,
    status: str = "received",
    observation_id: str = "observation-1",
    schedule_id: str = "schedule-rgb",
    epoch_id: str | None = "epoch-rgb-1",
    frame_id: int = 100,
    timestamp_s: float = 5.0,
    sequence: int = 1,
    monotonic_ns: int = 1000,
    clock_id: str = "clock-1",
    classifications: list[str] | None = None,
    duplicate_of: str | None = None,
    sensor_id: str = "sensor-rgb",
) -> dict:
    if classifications is None:
        classifications = ["invalid_payload"] if status == "invalid" else []
    arrival = {
        "arrival_timestamp_utc": "2026-01-01T00:00:00Z",
        "arrival_monotonic_ns": monotonic_ns,
        "arrival_sequence": sequence,
        "arrival_clock_id": clock_id,
    }
    simulation = {"frame_id": frame_id, "timestamp_s": timestamp_s}
    return {
        "observation_id": observation_id,
        "session_id": "550e8400-e29b-41d4-a716-446655440000",
        "sensor_id": sensor_id,
        "sensor_schedule_id": schedule_id,
        "epoch_id": epoch_id,
        "callback_status": status,
        "classifications": classifications,
        "expected_simulation": simulation if status != "callback_error" else simulation,
        "observed_simulation": simulation if status in {"received", "invalid"} else (
            None if status == "missing" else simulation
        ),
        "arrival": arrival if status in {"received", "invalid", "callback_error"} else None,
        "measurement_ref": (
            f"frame-{frame_id}/rgb"
            if status == "received" and "duplicate" not in classifications
            else None
        ),
        "payload_ref": (
            f"rgb/frame-{frame_id}.raw"
            if status in {"received", "invalid"}
            else None
        ),
        "duplicate_of_observation_id": duplicate_of,
        "resolves_missing_observation_id": None,
        "reason": (
            "Synthetic callback error"
            if status == "callback_error"
            else "Synthetic missing callback"
            if status == "missing"
            else "Synthetic invalid payload"
            if status == "invalid"
            else None
        ),
        "callback_error_code": "synthetic_error" if status == "callback_error" else None,
    }


def _stage2_dataset(
    *,
    schedule: dict | None = None,
    observations: list[dict] | None = None,
    sensor_type: str = "rgb",
    sensor_id: str = "sensor-rgb",
) -> dict:
    dataset = _minimal_v2_dataset()
    dataset["sessions"] = [_v2_stage2_session(sensor_type=sensor_type, sensor_id=sensor_id)]
    dataset["sensor_schedules"] = [] if schedule is None else [schedule]
    dataset["callback_observations"] = observations or []
    return dataset


def _v2_stage2_frame(
    frame_id: int,
    timestamp_s: float,
    *,
    session_id: str = "550e8400-e29b-41d4-a716-446655440000",
) -> dict:
    transform = {
        "location_m": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    }
    return {
        "frame_key": f"{session_id}/sequence-1/{frame_id}",
        "session_id": session_id,
        "sequence_id": "sequence-1",
        "frame_id": frame_id,
        "timestamp_s": timestamp_s,
        "world_snapshot": {"frame_id": frame_id, "timestamp_s": timestamp_s},
        "vehicle_state": {
            "actor_id": 1,
            "blueprint_id": "vehicle.synthetic",
            "world_transform": transform,
            "velocity_world_mps": {"x": 0.0, "y": 0.0, "z": 0.0},
            "measured_speed_mps": 0.0,
            "measured_speed_kmh": 0.0,
            "signed_longitudinal_speed_mps": 0.0,
            "commanded_speed_mps": 0.0,
            "control_command": {},
            "control_source": "synthetic",
            "acceleration": None,
            "angular_velocity": None,
        },
        "scenario_environment": _v2_stage2_session()["scenario_environment"],
        "sensor_measurements": {
            "rgb": {
                "sensor_id": "sensor-rgb",
                "sensor_type": "rgb",
                "measurement_status": "captured",
                "measurement_frame_id": frame_id,
                "measurement_timestamp_s": timestamp_s,
                "sensor_transform": transform,
                "raw_path": f"rgb/frame_{frame_id}.raw",
                "encoding": "synthetic",
                "shape": [720, 1280, 4],
                "dtype": "uint8",
                "byte_count": 3686400,
                "sha256": "a" * 64,
                "sync_status": "exact",
                "quality_issues": [],
                "observation_id": f"observation-{frame_id}",
            }
        },
        "quality_status": "valid",
        "quality_issues": [],
    }


def _v2_flow_evidence_dataset(
    *,
    validation_state: str = "passed",
    flow_status: str = "validated",
) -> dict:
    dataset = _stage2_dataset()
    session_id = dataset["sessions"][0]["session_id"]
    first = _v2_stage2_frame(100, 5.0, session_id=session_id)
    second = _v2_stage2_frame(101, 5.05, session_id=session_id)

    depth_measurement = copy.deepcopy(first["sensor_measurements"]["rgb"])
    depth_measurement.update(
        sensor_id="sensor-depth",
        sensor_type="depth",
        raw_path="depth/frame_100.raw",
        encoding="synthetic-depth",
        dtype="float32",
        shape=[720, 1280],
        observation_id="depth-observation-100",
    )
    first["sensor_measurements"]["depth"] = depth_measurement

    flow_id = "flow-100-101"
    pair_id = "pair-100-101"
    validation_id = "validation-100-101"
    pair = {
        "pair_id": pair_id,
        "session_id": session_id,
        "sequence_id": "sequence-1",
        "source_frame_id": 100,
        "target_frame_id": 101,
        "source_timestamp_s": 5.0,
        "target_timestamp_s": 5.05,
        "delta_t_s": 0.05,
        "source_rgb_ref": first["frame_key"],
        "target_rgb_ref": second["frame_key"],
        "flow_label_ref": flow_id,
        "pair_status": "valid",
        "pair_issues": [],
    }
    flow = {
        "flow_id": flow_id,
        "session_id": session_id,
        "sequence_id": "sequence-1",
        "measurement_frame_id": 101,
        "measurement_timestamp_s": 5.05,
        "interval_start_frame_id": 100,
        "interval_end_frame_id": 101,
        "flow_label_status": flow_status,
        "flow_direction": "source_to_target",
        "coordinate_convention": "image_uv_right_down",
        "flow_units": "pixels_per_interval",
        "flow_timebase": "per_capture",
        "flow_scale_status": "validated",
        "spatial_alignment_status": "validated",
        "raw_data_ref": "flow/flow-100-101.raw",
        "raw_dtype": "<f4",
        "raw_shape": [720, 1280, 2],
        "raw_channel_order": ["vx", "vy"],
        "derived_data_ref": None,
        "validity_mask_ref": None,
        "invalid_pixel_policy": "unresolved",
        "validation_record_ref": validation_id,
        "accepted_validation_record_id": validation_id if flow_status == "validated" else None,
    }
    validation = _flow_validation_record(
        approval_required=True,
        reviewer_ref="reviewer-synthetic",
    )
    validation.update(
        validation_record_id=validation_id,
        flow_label_id=flow_id,
        rgb_pair_ref=pair_id,
        validation_state=validation_state,
        interval_start_frame_id=100,
        interval_end_frame_id=101,
        temporal_direction="source_to_target",
        coordinate_convention="image_uv_right_down",
        units="pixels_per_interval",
    )
    validation["reference_evidence"][0].update(
        role="independent_reference",
        method="synthetic_geometric_reference",
        evidence_ref="depth/frame_100.raw",
    )
    if validation_state != "passed":
        validation["failure_reasons"] = ["Synthetic non-passing validation"]
        validation["reference_evidence"] = []

    dataset["frames"] = [first, second]
    dataset["rgb_pairs"] = [pair]
    dataset["flow_labels"] = [flow]
    dataset["flow_validation_records"] = [validation]
    return dataset


def _set_stage2_session_bounds(dataset: dict, end_frame: int | None) -> dict:
    session = dataset["sessions"][0]
    session["simulation_start_frame_id"] = 100
    session["simulation_end_frame_id"] = end_frame
    session["simulation_end_timestamp_s"] = 10.0 if end_frame is not None else None
    if end_frame is None:
        session["status"] = "running"
        session["ended_at_utc"] = None
        session["current_finalization_id"] = None
        dataset["session_finalizations"] = []
    else:
        session["status"] = "complete"
        session["ended_at_utc"] = "2026-01-01T00:00:10Z"
        session["current_finalization_id"] = "finalization-synthetic"
        dataset["session_finalizations"] = [
            _v2_finalization("finalization-synthetic", 1, None)
        ]
    return dataset

def test_v2_valid_schedule_with_valid_epochs() -> None:
    issues = validate_dataset_v2(_stage2_dataset(schedule=_v2_stage2_schedule()))

    assert issues == []


def test_v2_overlapping_epochs_rejected() -> None:
    schedule = _v2_stage2_schedule(
        epochs=[
            _v2_stage2_epoch(epoch_id="epoch-1", start=100, end=150),
            _v2_stage2_epoch(epoch_id="epoch-2", start=140, end=200),
        ]
    )

    issues = validate_dataset_v2(_stage2_dataset(schedule=schedule))

    assert any("overlap" in issue.message for issue in issues)


def test_v2_invalid_epoch_frame_ranges_rejected() -> None:
    schedule = _v2_stage2_schedule(
        epochs=[_v2_stage2_epoch(start=150, end=150)]
    )

    issues = validate_dataset_v2(_stage2_dataset(schedule=schedule))

    assert any("greater than start_frame_id" in issue.message for issue in issues)


def test_v2_callback_unknown_schedule_or_epoch_rejected() -> None:
    unknown_schedule = _v2_stage2_callback(schedule_id="unknown-schedule")
    unknown_epoch = _v2_stage2_callback(epoch_id="unknown-epoch")

    for callback in (unknown_schedule, unknown_epoch):
        dataset = _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
        issues = validate_dataset_v2(dataset)
        assert any(
            "unknown sensor schedule" in issue.message
            or "unknown epoch" in issue.message
            for issue in issues
        )


def test_v2_callback_wrong_session_or_sensor_rejected() -> None:
    wrong_session = _v2_stage2_callback()
    wrong_session["session_id"] = "550e8400-e29b-41d4-a716-446655440001"
    wrong_sensor = _v2_stage2_callback(sensor_id="sensor-other")

    for callback in (wrong_session, wrong_sensor):
        issues = validate_dataset_v2(
            _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
        )
        assert any(
            "does not match referenced sensor schedule" in issue.message
            for issue in issues
        )


def test_v2_callback_outside_epoch_range_rejected() -> None:
    callback = _v2_stage2_callback(frame_id=200)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert any("outside epoch" in issue.message for issue in issues)


def test_v2_valid_received_callback_accepted() -> None:
    callback = _v2_stage2_callback(status="received", frame_id=100)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert issues == []


def test_v2_valid_missing_periodic_observation_accepted() -> None:
    callback = _v2_stage2_callback(status="missing", frame_id=102)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert issues == []


def test_v2_missing_event_driven_observation_rejected() -> None:
    epoch = _v2_stage2_epoch(rule={"kind": "event_driven"})
    callback = _v2_stage2_callback(status="missing", frame_id=100)

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(epochs=[epoch]),
            observations=[callback],
        )
    )

    assert any("missing observation is not valid" in issue.message for issue in issues)


def test_v2_invalid_callback_is_distinct_from_missing() -> None:
    callback = _v2_stage2_callback(status="invalid", frame_id=100)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert not any("missing observation" in issue.message for issue in issues)
    assert issues == []


def test_v2_callback_error_follows_callback_error_rules() -> None:
    callback = _v2_stage2_callback(status="callback_error", frame_id=100)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert issues == []


def test_v2_valid_duplicate_accepted() -> None:
    original = _v2_stage2_callback(
        status="received",
        observation_id="observation-original",
        sequence=1,
        monotonic_ns=1000,
    )
    duplicate = _v2_stage2_callback(
        status="received",
        observation_id="observation-duplicate",
        sequence=2,
        monotonic_ns=1100,
        classifications=["duplicate"],
        duplicate_of="observation-original",
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[original, duplicate],
        )
    )

    assert issues == []


def test_v2_duplicate_unrelated_or_nonexistent_rejected() -> None:
    original = _v2_stage2_callback(
        observation_id="observation-original",
        schedule_id="schedule-rgb",
    )
    unrelated = _v2_stage2_callback(
        observation_id="observation-other",
        schedule_id="schedule-other",
    )
    duplicate = _v2_stage2_callback(
        observation_id="observation-duplicate",
        classifications=["duplicate"],
        duplicate_of="observation-other",
    )

    schedule = _v2_stage2_schedule()
    unrelated["sensor_schedule_id"] = "schedule-other"
    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=schedule,
            observations=[original, unrelated, duplicate],
        )
    )

    assert any("valid earlier received observation" in issue.message for issue in issues)

    nonexistent = _v2_stage2_callback(
        observation_id="observation-duplicate",
        classifications=["duplicate"],
        duplicate_of="observation-missing",
    )
    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[original, nonexistent],
        )
    )
    assert any("valid earlier received observation" in issue.message for issue in issues)


def test_v2_duplicate_does_not_add_second_accepted_measurement() -> None:
    original = _v2_stage2_callback(
        observation_id="observation-original",
    )
    duplicate = _v2_stage2_callback(
        observation_id="observation-duplicate",
        sequence=2,
        monotonic_ns=1100,
        classifications=["duplicate"],
        duplicate_of="observation-original",
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[original, duplicate],
        )
    )

    assert issues == []
    assert duplicate["measurement_ref"] is None


def test_v2_decreasing_monotonic_time_within_clock_rejected() -> None:
    first = _v2_stage2_callback(sequence=1, monotonic_ns=2000)
    second = _v2_stage2_callback(
        observation_id="observation-2",
        sequence=2,
        monotonic_ns=1000,
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[first, second],
        )
    )

    assert any("monotonic arrival time decreased" in issue.message for issue in issues)


def test_v2_different_clock_ids_are_not_compared() -> None:
    first = _v2_stage2_callback(sequence=1, monotonic_ns=2000, clock_id="clock-1")
    second = _v2_stage2_callback(
        observation_id="observation-2",
        sequence=2,
        monotonic_ns=100,
        clock_id="clock-2",
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[first, second],
        )
    )

    assert not any("monotonic arrival time decreased" in issue.message for issue in issues)


def test_v2_expected_frame_consistency_checked_when_evaluable() -> None:
    callback = _v2_stage2_callback(frame_id=101)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert any("not a valid slot" in issue.message or "differs from expected" in issue.message
               for issue in issues)


def test_v2_unevaluable_schedule_policy_not_guessing_missing_slots() -> None:
    epoch = _v2_stage2_epoch(rule={"kind": "versioned_evaluator", "evaluator_id": "evaluator", "evaluator_version": "1"})
    callback = _v2_stage2_callback(status="missing", frame_id=137)

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(epochs=[epoch]),
            observations=[callback],
        )
    )

    assert not any("valid periodic slot" in issue.message for issue in issues)


def test_v2_cross_schedule_epochs_overlap_rejected() -> None:
    first = _v2_stage2_schedule(
        schedule_id="schedule-1",
        epochs=[_v2_stage2_epoch(epoch_id="epoch-1", start=100, end=150)],
    )
    second = _v2_stage2_schedule(
        schedule_id="schedule-2",
        epochs=[_v2_stage2_epoch(epoch_id="epoch-2", start=140, end=200)],
    )
    dataset = _stage2_dataset()
    dataset["sensor_schedules"] = [first, second]

    issues = validate_dataset_v2(dataset)

    assert any("overlap" in issue.message for issue in issues)


def test_v2_cross_schedule_epochs_nonoverlap_accepted() -> None:
    first = _v2_stage2_schedule(
        schedule_id="schedule-1",
        epochs=[_v2_stage2_epoch(epoch_id="epoch-1", start=100, end=150)],
    )
    second = _v2_stage2_schedule(
        schedule_id="schedule-2",
        epochs=[_v2_stage2_epoch(epoch_id="epoch-2", start=150, end=200)],
    )
    dataset = _stage2_dataset()
    dataset["sensor_schedules"] = [first, second]

    assert validate_dataset_v2(dataset) == []


@pytest.mark.parametrize(
    ("epoch_start", "epoch_end", "should_reject"),
    [
        (99, 150, True),
        (100, 202, True),
        (100, 201, False),
        (100, None, False),
    ],
)
def test_v2_epoch_session_boundaries(
    epoch_start: int,
    epoch_end: int | None,
    should_reject: bool,
) -> None:
    dataset = _stage2_dataset(
        schedule=_v2_stage2_schedule(
            epochs=[_v2_stage2_epoch(start=epoch_start, end=epoch_end)]
        )
    )
    _set_stage2_session_bounds(dataset, 200)

    issues = validate_dataset_v2(dataset)
    boundary_issue = any(
        "precedes the session start" in issue.message
        or "exceeds the session inclusive end" in issue.message
        for issue in issues
    )

    assert boundary_issue is should_reject


def test_v2_open_ended_epoch_handled_against_session_end() -> None:
    dataset = _stage2_dataset(
        schedule=_v2_stage2_schedule(
            epochs=[_v2_stage2_epoch(start=200, end=None)]
        )
    )
    _set_stage2_session_bounds(dataset, 200)

    assert validate_dataset_v2(dataset) == []


def test_v2_open_ended_and_finite_epoch_overlap_at_session_end_rejected() -> None:
    schedule = _v2_stage2_schedule(
        epochs=[
            _v2_stage2_epoch(epoch_id="epoch-finite", start=190, end=201),
            _v2_stage2_epoch(epoch_id="epoch-open", start=200, end=None),
        ]
    )
    dataset = _stage2_dataset(schedule=schedule)
    _set_stage2_session_bounds(dataset, 200)

    issues = validate_dataset_v2(dataset)

    assert any("overlap" in issue.message for issue in issues)


def test_v2_open_ended_epoch_start_after_session_end_rejected() -> None:
    schedule = _v2_stage2_schedule(
        epochs=[_v2_stage2_epoch(epoch_id="epoch-open", start=201, end=None)]
    )
    dataset = _stage2_dataset(schedule=schedule)
    _set_stage2_session_bounds(dataset, 200)

    issues = validate_dataset_v2(dataset)

    assert any(
        "open-ended epoch start exceeds the session inclusive end frame" in issue.message
        for issue in issues
    )


def test_v2_duplicate_schedule_ids_rejected() -> None:
    first = _v2_stage2_schedule(schedule_id="schedule-duplicate")
    second = _v2_stage2_schedule(
        schedule_id="schedule-duplicate",
        epochs=[_v2_stage2_epoch(epoch_id="epoch-2", start=200, end=250)],
    )
    dataset = _stage2_dataset()
    dataset["sensor_schedules"] = [first, second]

    issues = validate_dataset_v2(dataset)

    assert any("duplicate sensor_schedule_id" in issue.message for issue in issues)


def test_v2_duplicate_epoch_ids_rejected() -> None:
    schedule = _v2_stage2_schedule(
        epochs=[
            _v2_stage2_epoch(epoch_id="epoch-duplicate", start=100, end=150),
            _v2_stage2_epoch(epoch_id="epoch-duplicate", start=150, end=200),
        ]
    )

    issues = validate_dataset_v2(_stage2_dataset(schedule=schedule))

    assert any("duplicate epoch_id" in issue.message for issue in issues)


def test_v2_duplicate_observation_ids_rejected() -> None:
    first = _v2_stage2_callback(observation_id="observation-duplicate")
    second = _v2_stage2_callback(
        observation_id="observation-duplicate",
        sequence=2,
        monotonic_ns=1100,
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[first, second],
        )
    )

    assert any("duplicate observation_id" in issue.message for issue in issues)


@pytest.mark.parametrize("callback_status", ["received", "invalid", "callback_error"])
def test_v2_null_epoch_rejected_for_associated_callback(callback_status: str) -> None:
    callback = _v2_stage2_callback(status=callback_status, epoch_id=None)

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=_v2_stage2_schedule(), observations=[callback])
    )

    assert any("null epoch_id" in issue.message for issue in issues)


def test_v2_duplicate_later_target_by_sequence_rejected() -> None:
    later_target = _v2_stage2_callback(
        observation_id="target-later",
        sequence=3,
        monotonic_ns=1300,
    )
    duplicate = _v2_stage2_callback(
        observation_id="duplicate",
        sequence=2,
        monotonic_ns=1200,
        classifications=["duplicate"],
        duplicate_of="target-later",
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[duplicate, later_target],
        )
    )

    assert any("valid earlier received observation" in issue.message for issue in issues)


def test_v2_duplicate_demonstrably_earlier_target_accepted() -> None:
    target = _v2_stage2_callback(
        observation_id="target-earlier",
        sequence=1,
        monotonic_ns=1000,
    )
    duplicate = _v2_stage2_callback(
        observation_id="duplicate",
        sequence=2,
        monotonic_ns=1100,
        classifications=["duplicate"],
        duplicate_of="target-earlier",
    )

    issues = validate_dataset_v2(
        _stage2_dataset(
            schedule=_v2_stage2_schedule(),
            observations=[target, duplicate],
        )
    )

    assert issues == []


def test_v2_callback_unselected_or_disabled_schedule_rejected() -> None:
    callback = _v2_stage2_callback(status="received")
    schedule = _v2_stage2_schedule(enabled_status="disabled")

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=schedule, observations=[callback])
    )

    assert any("unselected or disabled" in issue.message for issue in issues)


def test_v2_unexpected_callback_on_disabled_schedule_allowed() -> None:
    callback = _v2_stage2_callback(
        status="received",
        classifications=["unexpected"],
    )
    schedule = _v2_stage2_schedule(enabled_status="disabled")

    issues = validate_dataset_v2(
        _stage2_dataset(schedule=schedule, observations=[callback])
    )

    assert not any("unselected or disabled" in issue.message for issue in issues)


def test_v2_missing_expected_timestamp_checked_when_evaluable() -> None:
    epoch = _v2_stage2_epoch(
        rule={"kind": "every_world_frame"},
    )
    epoch["synchronization_requirements"]["policy"] = (
        "exact_frame_and_configured_timestamp_tolerance"
    )
    callback = _v2_stage2_callback(status="missing", frame_id=100)
    callback["expected_simulation"]["timestamp_s"] = 5.5
    dataset = _stage2_dataset(
        schedule=_v2_stage2_schedule(epochs=[epoch]),
        observations=[callback],
    )
    dataset["frames"] = [_v2_stage2_frame(100, 5.0)]

    issues = validate_dataset_v2(dataset)

    assert any("missing observation timestamp differs" in issue.message for issue in issues)


def test_v2_unevaluable_timestamp_policy_not_guess_failure() -> None:
    epoch = _v2_stage2_epoch(rule={"kind": "every_world_frame"})
    epoch["synchronization_requirements"]["policy"] = "explicit_join"
    callback = _v2_stage2_callback(status="received", frame_id=100)
    callback["observed_simulation"]["timestamp_s"] = 99.0
    callback["expected_simulation"]["timestamp_s"] = 5.0
    dataset = _stage2_dataset(
        schedule=_v2_stage2_schedule(epochs=[epoch]),
        observations=[callback],
    )

    issues = validate_dataset_v2(dataset)

    assert not any("timestamp differs" in issue.message for issue in issues)


def test_v2_exact_frame_matches_frame_despite_different_timestamp_representation() -> None:
    epoch = _v2_stage2_epoch(rule={"kind": "every_world_frame"})
    epoch["synchronization_requirements"]["policy"] = "exact_frame"
    callback = _v2_stage2_callback(status="received", frame_id=100)
    callback["observed_simulation"]["timestamp_s"] = 5.0000001
    callback["expected_simulation"]["timestamp_s"] = 5.0
    dataset = _stage2_dataset(
        schedule=_v2_stage2_schedule(epochs=[epoch]),
        observations=[callback],
    )

    issues = validate_dataset_v2(dataset)

    assert not any("timestamp differs" in issue.message for issue in issues)
    assert not any("differs from expected" in issue.message for issue in issues)


def _v2_finalization(
    finalization_id: str,
    revision: int,
    supersedes: str | None,
    *,
    session_id: str = "550e8400-e29b-41d4-a716-446655440000",
    technical_status: str = "passed",
    check_status: str = "passed",
) -> dict:
    failure_reasons = [] if technical_status == "passed" else ["Synthetic non-passing finalization"]
    return {
        "finalization_id": finalization_id,
        "session_id": session_id,
        "finalized_at_utc": f"2026-01-01T00:00:{revision:02d}Z",
        "revision": revision,
        "policy_id": "finalization-policy",
        "policy_version": "1",
        "technical_status": technical_status,
        "required_check_ids": ["structural-check"],
        "checks": [
            {
                "check_id": "structural-check",
                "status": check_status,
                "failure_reasons": [] if check_status == "passed" else ["Synthetic check issue"],
                "evidence_refs": [],
                "expected_count": None,
                "observed_count": None,
            }
        ],
        "failure_reasons": failure_reasons,
        "supersedes_finalization_id": supersedes,
    }


def _v2_finalization_dataset(
    finalizations: list[dict],
    *,
    current_id: str | None,
    session_status: str = "complete",
) -> dict:
    dataset = _stage2_dataset()
    session = dataset["sessions"][0]
    session["status"] = session_status
    session["current_finalization_id"] = current_id
    if session_status == "running":
        session["ended_at_utc"] = None
        session["simulation_end_frame_id"] = None
        session["simulation_end_timestamp_s"] = None
    else:
        session["ended_at_utc"] = "2026-01-01T00:00:10Z"
        session["simulation_end_frame_id"] = 200
        session["simulation_end_timestamp_s"] = 10.0
    if session_status in {"incomplete", "failed", "invalid"}:
        session["status_reasons"] = ["Synthetic non-passing session"]
    else:
        session["status_reasons"] = []
    dataset["session_finalizations"] = finalizations
    return dataset


def test_v2_valid_first_finalization() -> None:
    finalization = _v2_finalization("finalization-1", 1, None)
    issues = validate_dataset_v2(
        _v2_finalization_dataset([finalization], current_id="finalization-1")
    )
    assert issues == []


def test_v2_valid_two_revision_chain() -> None:
    first = _v2_finalization("finalization-1", 1, None)
    second = _v2_finalization("finalization-2", 2, "finalization-1")
    issues = validate_dataset_v2(
        _v2_finalization_dataset([first, second], current_id="finalization-2")
    )
    assert issues == []


def test_v2_valid_three_revision_chain() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-1"),
        _v2_finalization("finalization-3", 3, "finalization-2"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-3")
    )
    assert issues == []


def test_v2_duplicate_finalization_ids_rejected() -> None:
    first = _v2_finalization("finalization-duplicate", 1, None)
    duplicate = _v2_finalization("finalization-duplicate", 2, "finalization-duplicate")
    issues = validate_dataset_v2(
        _v2_finalization_dataset([first, duplicate], current_id="finalization-duplicate")
    )
    assert any("duplicate finalization_id" in issue.message for issue in issues)


def test_v2_missing_session_reference_rejected() -> None:
    finalization = _v2_finalization(
        "finalization-1",
        1,
        None,
        session_id="550e8400-e29b-41d4-a716-446655440099",
    )
    issues = validate_dataset_v2(
        _v2_finalization_dataset([finalization], current_id="finalization-1")
    )
    assert any("unknown session reference" in issue.message for issue in issues)


def test_v2_duplicate_revision_numbers_rejected() -> None:
    first = _v2_finalization("finalization-1", 1, None)
    duplicate = _v2_finalization("finalization-2", 1, None)
    issues = validate_dataset_v2(
        _v2_finalization_dataset([first, duplicate], current_id="finalization-2")
    )
    assert any("duplicate revision" in issue.message for issue in issues)


def test_v2_revision_sequence_gap_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-3", 3, "finalization-1"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-3")
    )
    assert any("missing revision 2" in issue.message for issue in issues)


def test_v2_first_revision_supersession_rejected() -> None:
    finalization = _v2_finalization("finalization-1", 1, "finalization-old")
    issues = validate_dataset_v2(
        _v2_finalization_dataset([finalization], current_id="finalization-1")
    )
    assert any("revision 1 must have supersedes" in issue.message for issue in issues)


def test_v2_later_revision_missing_supersession_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, None),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-2")
    )
    assert any("must supersede the immediately preceding revision" in issue.message for issue in issues)


def test_v2_wrong_session_supersession_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization(
            "finalization-2",
            2,
            "finalization-1",
            session_id="550e8400-e29b-41d4-a716-446655440000",
        ),
    ]
    records[1]["supersedes_finalization_id"] = "foreign-finalization"
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-2")
    )
    assert any("missing superseded finalization" in issue.message for issue in issues)


def test_v2_self_supersession_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-2"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-2")
    )
    assert any("cannot supersede itself" in issue.message for issue in issues)


def test_v2_branching_chain_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-1"),
        _v2_finalization("finalization-3", 2, "finalization-1"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-3")
    )
    assert any("branching supersession" in issue.message or "duplicate revision" in issue.message for issue in issues)


def test_v2_cyclic_chain_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, "finalization-3"),
        _v2_finalization("finalization-2", 2, "finalization-1"),
        _v2_finalization("finalization-3", 3, "finalization-2"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-3")
    )
    assert any("cyclic" in issue.message or "revision 1 must" in issue.message for issue in issues)


def test_v2_disconnected_chain_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-1"),
        _v2_finalization("finalization-disconnected", 3, "missing-finalization"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-2")
    )
    assert any("disconnected" in issue.message or "missing superseded" in issue.message for issue in issues)


def test_v2_missing_superseded_record_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-missing"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-2")
    )
    assert any("missing superseded finalization" in issue.message for issue in issues)


def test_v2_multiple_terminal_records_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-1"),
    ]
    records.append(_v2_finalization("finalization-3", 2, None))
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-3")
    )
    assert any("exactly one authoritative terminal" in issue.message or "duplicate revision" in issue.message for issue in issues)


def test_v2_incorrect_current_finalization_rejected() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None),
        _v2_finalization("finalization-2", 2, "finalization-1"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-1")
    )
    assert any("current_finalization_id must equal authoritative" in issue.message for issue in issues)


@pytest.mark.parametrize(
    ("technical_status", "session_status"),
    [
        ("incomplete", "failed"),
        ("failed", "invalid"),
        ("invalid", "complete"),
        ("passed", "failed"),
    ],
)
def test_v2_session_status_inconsistent_with_authoritative_rejected(
    technical_status: str,
    session_status: str,
) -> None:
    finalization = _v2_finalization(
        "finalization-1",
        1,
        None,
        technical_status=technical_status,
    )
    issues = validate_dataset_v2(
        _v2_finalization_dataset(
            [finalization],
            current_id="finalization-1",
            session_status=session_status,
        )
    )
    assert any("inconsistent with authoritative" in issue.message for issue in issues)


def test_v2_historical_revision_does_not_override_authoritative_status() -> None:
    records = [
        _v2_finalization("finalization-1", 1, None, technical_status="failed"),
        _v2_finalization("finalization-2", 2, "finalization-1", technical_status="passed"),
    ]
    issues = validate_dataset_v2(
        _v2_finalization_dataset(records, current_id="finalization-2")
    )
    assert not any("historical" in issue.message for issue in issues)
    assert issues == []


def test_v2_running_session_with_finalization_rejected() -> None:
    finalization = _v2_finalization("finalization-1", 1, None)
    issues = validate_dataset_v2(
        _v2_finalization_dataset(
            [finalization],
            current_id="finalization-1",
            session_status="running",
        )
    )
    assert any("running session cannot have" in issue.message for issue in issues)


@pytest.mark.parametrize("session_status", ["complete", "incomplete", "failed", "invalid"])
def test_v2_session_without_finalization_cannot_claim_finalized_status(
    session_status: str,
) -> None:
    issues = validate_dataset_v2(
        _v2_finalization_dataset([], current_id=None, session_status=session_status)
    )
    assert any("has no session finalization" in issue.message for issue in issues)


def test_v2_not_assessed_check_is_not_treated_as_passed() -> None:
    finalization = _v2_finalization(
        "finalization-1",
        1,
        None,
        technical_status="passed",
        check_status="not_assessed",
    )
    issues = validate_dataset_v2(
        _v2_finalization_dataset([finalization], current_id="finalization-1")
    )
    assert any("cannot contain not_assessed check" in issue.message for issue in issues)


def test_v2_flow_validation_evidence_resolves_and_is_accepted() -> None:
    dataset = _v2_flow_evidence_dataset()

    assert validate_dataset_v2(dataset) == []


def test_v2_flow_validation_unresolved_flow_or_pair_reference_rejected() -> None:
    missing_flow = _v2_flow_evidence_dataset()
    missing_flow["flow_validation_records"][0]["flow_label_id"] = "missing-flow"
    missing_pair = _v2_flow_evidence_dataset()
    missing_pair["flow_validation_records"][0]["rgb_pair_ref"] = "missing-pair"

    assert any(
        "unknown flow label reference" in issue.message
        for issue in validate_dataset_v2(missing_flow)
    )
    assert any(
        "unknown RGB pair reference" in issue.message
        for issue in validate_dataset_v2(missing_pair)
    )


def test_v2_flow_validation_session_and_frame_mismatches_rejected() -> None:
    wrong_session = _v2_flow_evidence_dataset()
    wrong_session["rgb_pairs"][0]["session_id"] = "550e8400-e29b-41d4-a716-446655440099"
    wrong_interval = _v2_flow_evidence_dataset()
    wrong_interval["flow_validation_records"][0]["interval_end_frame_id"] = 102

    assert any(
        "same session" in issue.message
        for issue in validate_dataset_v2(wrong_session)
    )
    assert any(
        "must match the RGB pair" in issue.message
        for issue in validate_dataset_v2(wrong_interval)
    )


@pytest.mark.parametrize("validation_state", ["pending", "failed", "rejected", "not_assessed"])
def test_v2_nonpassing_validation_does_not_validate_flow_label(
    validation_state: str,
) -> None:
    dataset = _v2_flow_evidence_dataset(
        validation_state=validation_state,
        flow_status="unresolved",
    )
    dataset["flow_labels"][0]["accepted_validation_record_id"] = None

    issues = validate_dataset_v2(dataset)

    assert not any(
        "cannot be considered validated" in issue.message
        for issue in issues
    )
    assert not any(
        "must have validation_state 'passed'" in issue.message
        for issue in issues
    )


def test_v2_validated_flow_rejects_nonpassing_accepted_validation() -> None:
    dataset = _v2_flow_evidence_dataset(
        validation_state="pending",
        flow_status="validated",
    )

    issues = validate_dataset_v2(dataset)

    assert any(
        "requires a passed validation record" in issue.message
        for issue in issues
    )


def test_v2_farneback_only_evidence_does_not_validate_flow() -> None:
    dataset = _v2_flow_evidence_dataset()
    evidence = dataset["flow_validation_records"][0]["reference_evidence"][0]
    evidence.update(
        role="independent_reference",
        method="Farneback optical flow comparison",
        evidence_ref="depth/frame_100.raw",
    )

    issues = validate_dataset_v2(dataset)

    assert any(
        "Farneback evidence is insufficient" in issue.message
        for issue in issues
    )


def test_v2_passed_validation_rejects_unresolvable_independent_evidence() -> None:
    dataset = _v2_flow_evidence_dataset()
    dataset["flow_validation_records"][0]["reference_evidence"][0]["evidence_ref"] = (
        "missing/reference.raw"
    )

    issues = validate_dataset_v2(dataset)

    assert any(
        "does not resolve to a frame or measurement payload" in issue.message
        for issue in issues
    )


def test_v2_flow_label_reference_must_resolve_to_correct_validation_record() -> None:
    dataset = _v2_flow_evidence_dataset()
    dataset["flow_labels"][0]["accepted_validation_record_id"] = "missing-validation"

    issues = validate_dataset_v2(dataset)

    assert any(
        "unknown flow validation record reference" in issue.message
        for issue in issues
    )


def test_v2_flow_direction_units_and_coordinate_must_match_evidence() -> None:
    dataset = _v2_flow_evidence_dataset()
    validation = dataset["flow_validation_records"][0]
    validation["temporal_direction"] = "target_to_source"
    validation["coordinate_convention"] = "other"
    validation["units"] = "pixels_per_second"

    issues = validate_dataset_v2(dataset)

    assert any("flow direction" in issue.message for issue in issues)
    assert any("coordinate convention" in issue.message for issue in issues)
    assert any("flow units" in issue.message for issue in issues)


def test_v2_callback_status_shapes_are_structurally_distinct() -> None:
    session_id = "550e8400-e29b-41d4-a716-446655440000"
    expected = {"frame_id": 104, "timestamp_s": 5.2}
    observed = {"frame_id": 104, "timestamp_s": 5.2}
    arrival = {
        "arrival_timestamp_utc": "2026-01-01T00:00:00Z",
        "arrival_monotonic_ns": 1000,
        "arrival_sequence": 1,
        "arrival_clock_id": "collector-clock-1",
    }

    def callback(status: str) -> dict:
        return {
            "observation_id": f"observation-{status}",
            "session_id": session_id,
            "sensor_id": "camera-rgb",
            "sensor_schedule_id": "schedule-rgb",
            "epoch_id": "rgb-epoch-1",
            "callback_status": status,
            "classifications": [],
            "expected_simulation": expected,
            "observed_simulation": observed,
            "arrival": arrival,
            "measurement_ref": "frame-104/rgb",
            "payload_ref": "rgb/frame_104.raw",
            "duplicate_of_observation_id": None,
            "resolves_missing_observation_id": None,
            "reason": None,
            "callback_error_code": None,
        }

    received = callback("received")
    missing = callback("missing")
    missing.update(
        observed_simulation=None,
        arrival=None,
        measurement_ref=None,
        payload_ref=None,
        reason="Expected callback was not received before finalization.",
    )
    invalid = callback("invalid")
    invalid.update(
        classifications=["invalid_payload"],
        measurement_ref=None,
        reason="Payload failed decoding.",
    )
    callback_error = callback("callback_error")
    callback_error.update(
        observed_simulation=None,
        arrival=arrival,
        measurement_ref=None,
        payload_ref=None,
        reason="Handler failed before extracting measurement identity.",
        callback_error_code="decode_metadata_error",
    )

    for record in (received, missing, invalid, callback_error):
        assert validate_record_v2("callback_observation", record) == []

    invalid_missing = copy.deepcopy(missing)
    invalid_missing["arrival"] = arrival
    assert validate_record_v2("callback_observation", invalid_missing)


def _v2_latency_dataset(
    *,
    result_status: str = "complete",
    measured_latency_ms: float | None = 27.5,
) -> dict:
    dataset = _stage2_dataset()
    session = dataset["sessions"][0]
    session["split"] = "train"
    frame = _v2_stage2_frame(100, 5.0, session_id=session["session_id"])
    dataset["frames"] = [frame]
    experiment = _latency_experiment(50)
    experiment.update(
        source_sample_refs=[
            {
                "kind": "frame",
                "session_id": session["session_id"],
                "frame_ref": frame["frame_key"],
                "pair_ref": None,
            }
        ],
        measured_latency_ms=measured_latency_ms,
        inherited_split="train",
        result_status=result_status,
    )
    dataset["latency_experiments"] = [experiment]
    return dataset


def test_v2_valid_completed_latency_measurement_resolves_frame() -> None:
    dataset = _v2_latency_dataset()
    dataset["latency_delivery_observations"] = [
        {
            "delivery_observation_id": "delivery-1",
            "latency_experiment_id": "latency-synthetic",
            "source_sample_ref": copy.deepcopy(
                dataset["latency_experiments"][0]["source_sample_refs"][0]
            ),
            "delivery_status": "delivered",
            "send_timestamp_utc": "2026-01-01T00:00:00Z",
            "delivery_timestamp_utc": "2026-01-01T00:00:00.050Z",
            "measured_delivery_latency_ms": 50,
            "payload_ref": "payload-1",
            "reason": None,
        }
    ]

    assert validate_dataset_v2(dataset) == []


def test_v2_latency_rgb_pair_sample_resolves_consistent_frame_identities() -> None:
    dataset = _v2_latency_dataset()
    session_id = dataset["sessions"][0]["session_id"]
    first = dataset["frames"][0]
    second = _v2_stage2_frame(101, 5.05, session_id=session_id)
    dataset["frames"].append(second)
    pair = {
        "pair_id": "pair-100-101",
        "session_id": session_id,
        "sequence_id": "sequence-1",
        "source_frame_id": 100,
        "target_frame_id": 101,
        "source_timestamp_s": 5.0,
        "target_timestamp_s": 5.05,
        "delta_t_s": 0.05,
        "source_rgb_ref": first["frame_key"],
        "target_rgb_ref": second["frame_key"],
        "flow_label_ref": None,
        "pair_status": "valid",
        "pair_issues": [],
    }
    dataset["rgb_pairs"] = [pair]
    dataset["latency_experiments"][0]["source_sample_refs"] = [
        {
            "kind": "rgb_pair",
            "session_id": session_id,
            "frame_ref": None,
            "pair_ref": pair["pair_id"],
        }
    ]

    assert validate_dataset_v2(dataset) == []

    pair["target_rgb_ref"] = first["frame_key"]
    issues = validate_dataset_v2(dataset)
    assert any(
        "target_frame_id does not match its target_rgb_ref" in issue.message
        for issue in issues
    )


def test_v2_latency_rejects_missing_sample_and_experiment_references() -> None:
    missing_sample = _v2_latency_dataset()
    missing_sample["latency_experiments"][0]["source_sample_refs"][0]["frame_ref"] = (
        "missing-frame"
    )
    missing_experiment = _v2_latency_dataset()
    missing_experiment["latency_delivery_observations"] = [
        {
            "delivery_observation_id": "delivery-1",
            "latency_experiment_id": "missing-experiment",
            "source_sample_ref": copy.deepcopy(
                missing_experiment["latency_experiments"][0]["source_sample_refs"][0]
            ),
            "delivery_status": "delivered",
            "send_timestamp_utc": "2026-01-01T00:00:00Z",
            "delivery_timestamp_utc": "2026-01-01T00:00:00.050Z",
            "measured_delivery_latency_ms": 50,
            "payload_ref": "payload-1",
            "reason": None,
        }
    ]

    missing_sample_issues = validate_dataset_v2(missing_sample)
    missing_experiment_issues = validate_dataset_v2(missing_experiment)
    assert any("unknown frame reference" in issue.message for issue in missing_sample_issues)
    assert any(
        issue.path == "/latency_delivery_observations/0/latency_experiment_id"
        for issue in missing_experiment_issues
    )


def test_v2_latency_rejects_cross_session_sample_reference() -> None:
    dataset = _v2_latency_dataset()
    reference = dataset["latency_experiments"][0]["source_sample_refs"][0]
    reference["session_id"] = "550e8400-e29b-41d4-a716-446655440099"

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path.endswith("/source_sample_refs/0/session_id")
        and "different session" in issue.message
        for issue in issues
    )


def _synthetic_v3b_metadata(tmp_path, frame_ids=(41, 42, 43)):
    frames = []
    for frame_id in frame_ids:
        files = {
            "rgb": f"rgb/frame_{frame_id:08d}.png",
            "depth_raw_bgra_npy": f"depth/frame_{frame_id:08d}.npy",
            "optical_flow_raw_float32_npy": (
                f"optical_flow/frame_{frame_id:08d}.npy"
            ),
        }
        for path in files.values():
            file_path = tmp_path / path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(f"synthetic-{frame_id}-{path}".encode("ascii"))
        frames.append(
            {
                "frame_id": frame_id,
                "timestamp": 12.0 + (frame_id - frame_ids[0]) * 0.05,
                "files": files,
                "vehicle_transform": {
                    "location": {"x": 1.0, "y": 2.0, "z": 3.0},
                    "rotation_degrees": {"pitch": 0.0, "yaw": 15.0, "roll": 0.0},
                },
                "camera_transform": {
                    "location": {"x": 2.5, "y": 2.0, "z": 4.4},
                    "rotation_degrees": {"pitch": 0.0, "yaw": 15.0, "roll": 0.0},
                },
                "vehicle_speed_mps": 0.02,
            }
        )
    config = {
        "output_dir": str(tmp_path),
        "resolution": [1280, 720],
        "camera_fov_degrees": 90.0,
        "fixed_delta_seconds": 0.05,
        "capture_fps": 20.0,
        "timestamp_tolerance_seconds": 1e-6,
        "interval_tolerance_seconds": 1e-3,
        "vehicle_blueprint": "vehicle.tesla.model3",
        "sensor_blueprints": {
            "rgb": "sensor.camera.rgb",
            "depth": "sensor.camera.depth",
            "optical_flow": "sensor.camera.optical_flow",
        },
        "sensor_mount_relative_to_vehicle": {
            "x": 1.5,
            "y": 0.0,
            "z": 1.4,
            "pitch": 0.0,
            "yaw": 0.0,
            "roll": 0.0,
        },
    }
    environment = {
        "connection_verified": True,
        "carla_client_version": "0.9.16",
        "carla_server_version": "0.9.16",
        "map_name": "Town10HD_Opt",
        "weather_before_capture": {
            "cloudiness": 20.0,
            "precipitation": 0.0,
            "precipitation_deposits": 0.0,
            "wind_intensity": 10.0,
            "sun_azimuth_angle": 300.0,
            "sun_altitude_angle": 45.0,
            "fog_density": 2.0,
            "fog_distance": 0.75,
            "wetness": 0.0,
        },
        "world_settings_before_capture": {
            "substepping": True,
            "max_substep_delta_time": 0.01,
            "max_substeps": 5,
        },
    }
    report = {
        "status": "COMPLETE",
        "started_utc": "2026-12-01T10:00:00+00:00",
        "capture_completed_utc": "2026-12-01T10:00:05+00:00",
        "finished_utc": "2026-12-01T10:00:06+00:00",
        "first_frame_id": frame_ids[0],
        "last_frame_id": frame_ids[-1],
        "errors": [],
    }
    return {"frames": frames}, config, environment, report


def test_v3b_adapter_preserves_frame_ids_timestamps_and_sensor_pairs(tmp_path) -> None:
    source = _synthetic_v3b_metadata(tmp_path)
    adapted = adapt_v3b_metadata(
        *source,
        source_root=tmp_path,
        created_at_utc="2026-12-01T10:01:00+00:00",
    )
    dataset = adapted.dataset

    assert [frame["frame_id"] for frame in dataset["frames"]] == [41, 42, 43]
    assert [frame["timestamp_s"] for frame in dataset["frames"]] == [
        row["timestamp"] for row in source[0]["frames"]
    ]
    assert [
        frame["sensor_measurements"]["rgb"]["measurement_frame_id"]
        for frame in dataset["frames"]
    ] == [41, 42, 43]
    assert [
        frame["sensor_measurements"]["optical_flow"]["measurement_timestamp_s"]
        for frame in dataset["frames"]
    ] == [row["timestamp"] for row in source[0]["frames"]]
    assert dataset["frames"][0]["vehicle_state"]["measured_speed_mps"] == 0.02
    assert dataset["frames"][0]["vehicle_state"]["measured_speed_kmh"] == pytest.approx(
        0.072
    )
    assert dataset["frames"][0]["vehicle_state"]["world_transform"]["location_m"] == {
        "x": 1.0,
        "y": 2.0,
        "z": 3.0,
    }
    assert dataset["frames"][0]["vehicle_state"]["velocity_world_mps"] is None
    assert [
        (pair["source_frame_id"], pair["target_frame_id"])
        for pair in dataset["rgb_pairs"]
    ] == [(41, 42), (42, 43)]
    assert validate_record_v2("session", dataset["sessions"][0]) == []
    assert {
        sensor["sensor_type"]
        for sensor in dataset["sessions"][0]["sensor_inventory"]
    } == {"rgb", "depth", "optical_flow"}


def test_v3b_adapter_reports_missing_artifacts_and_unrepresented_metadata(tmp_path) -> None:
    source = _synthetic_v3b_metadata(tmp_path, frame_ids=(71, 72))
    missing_flow = tmp_path / source[0]["frames"][1]["files"]["optical_flow_raw_float32_npy"]
    missing_flow.unlink()

    adapted = adapt_v3b_metadata(
        *source,
        source_root=tmp_path,
        created_at_utc="2026-12-01T10:01:00+00:00",
    )

    missing_items = {entry["item"] for entry in adapted.report["missing_information"]}
    assert "sensor_schedules" in missing_items
    assert "callback_observations" in missing_items
    assert "latency_experiments and latency_delivery_observations" in missing_items
    assert "split assignments and split manifest" in missing_items
    assert (
        adapted.dataset["frames"][1]["sensor_measurements"]["optical_flow"][
            "measurement_status"
        ]
        == "invalid"
    )
    assert adapted.dataset["callback_observations"] == []
    assert adapted.dataset["sensor_schedules"] == []
    assert any("does not exist" in entry["reason"] for entry in adapted.report["missing_information"])


def test_v3b_adapter_never_promotes_flow_or_research_evidence(tmp_path) -> None:
    adapted = adapt_v3b_metadata(
        *_synthetic_v3b_metadata(tmp_path, frame_ids=(91, 92)),
        source_root=tmp_path,
        created_at_utc="2026-12-01T10:01:00+00:00",
    )
    dataset = adapted.dataset

    assert dataset["flow_validation_records"] == []
    assert dataset["research_assessments"] == []
    assert all(
        label["flow_label_status"] == "unverified"
        and label["validation_record_ref"] is None
        and label["accepted_validation_record_id"] is None
        and label["interval_start_frame_id"] is None
        and label["interval_end_frame_id"] is None
        for label in dataset["flow_labels"]
    )
    assert dataset["sessions"][0]["status"] == "incomplete"
    assert dataset["session_finalizations"][0]["technical_status"] == "incomplete"
    assert all(
        check["status"] != "passed"
        for finalization in dataset["session_finalizations"]
        for check in finalization["checks"]
    )
    assert adapted.report["v2_validation"]["result"] == "invalid"


def test_v3b_adapter_does_not_invent_missing_flow_references(tmp_path) -> None:
    source = _synthetic_v3b_metadata(tmp_path, frame_ids=(101,))
    source[0]["frames"][0]["files"].pop("optical_flow_raw_float32_npy")

    adapted = adapt_v3b_metadata(
        *source,
        source_root=tmp_path,
        created_at_utc="2026-12-01T10:01:00+00:00",
    )

    assert adapted.dataset["flow_labels"] == []
    assert any(
        entry["item"] == "flow label for frame 101"
        for entry in adapted.report["missing_information"]
    )


def test_v2_complete_latency_requires_a_measured_value() -> None:
    dataset = _v2_latency_dataset(measured_latency_ms=None)

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/latency_experiments/0/measured_latency_ms"
        and "requires a measured latency" in issue.message
        for issue in issues
    )


def test_v2_latency_split_must_match_source_session() -> None:
    dataset = _v2_latency_dataset()
    dataset["latency_experiments"][0]["inherited_split"] = "validation"

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/latency_experiments/0/inherited_split"
        and "match the source session split" in issue.message
        for issue in issues
    )


def test_v2_non_delivered_latency_observation_is_not_completed_measurement() -> None:
    dataset = _v2_latency_dataset()
    dataset["latency_delivery_observations"] = [
        {
            "delivery_observation_id": "delivery-1",
            "latency_experiment_id": "latency-synthetic",
            "source_sample_ref": copy.deepcopy(
                dataset["latency_experiments"][0]["source_sample_refs"][0]
            ),
            "delivery_status": "not_measured",
            "send_timestamp_utc": None,
            "delivery_timestamp_utc": None,
            "measured_delivery_latency_ms": 50,
            "payload_ref": None,
            "reason": "Synthetic unmeasured observation",
        }
    ]

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/latency_delivery_observations/0/measured_delivery_latency_ms"
        for issue in issues
    )


def test_v2_valid_train_validation_test_session_assignments() -> None:
    dataset = _minimal_v2_dataset()
    sessions = []
    for index, split in enumerate(("train", "validation", "test"), start=1):
        session = _v2_stage2_session()
        session["session_id"] = str(uuid.UUID(int=index))
        session["split"] = split
        sessions.append(session)
    dataset["sessions"] = sessions

    assert validate_dataset_v2(dataset) == []


def test_v2_duplicate_session_split_assignments_are_rejected() -> None:
    dataset = _minimal_v2_dataset()
    first = _v2_stage2_session()
    second = copy.deepcopy(first)
    first["split"] = "train"
    second["split"] = "test"
    dataset["sessions"] = [first, second]

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/sessions/1/session_id"
        and "split assignment is ambiguous" in issue.message
        for issue in issues
    )


def _split_manifest(assignments: dict[str, str]) -> dict:
    counts = {split: 0 for split in ("train", "validation", "test")}
    for split in assignments.values():
        if split in counts:
            counts[split] += 1
    return {
        "manifest_version": "1.0",
        "split_unit": "complete_session",
        "assignments": assignments,
        "session_counts": counts,
    }


def test_split_manifest_validates_complete_session_assignments() -> None:
    sessions = []
    assignments = {}
    for index, split in enumerate(("train", "validation", "test"), start=1):
        session_id = str(uuid.UUID(int=index))
        sessions.append({"session_id": session_id, "status": "complete", "split": split})
        assignments[session_id] = split

    assert validate_split_manifest(_split_manifest(assignments), sessions) == []


def test_split_manifest_rejects_missing_and_unknown_session_references() -> None:
    session_id = str(uuid.UUID(int=1))
    sessions = [{"session_id": session_id, "status": "complete", "split": "train"}]
    manifest = _split_manifest({"unknown-session": "test"})

    issues = validate_split_manifest(manifest, sessions)

    assert any("unknown session reference" in issue.message for issue in issues)
    assert any("missing split assignment" in issue.message for issue in issues)


def test_split_manifest_rejects_conflicting_assignments_and_counts() -> None:
    session_id = str(uuid.UUID(int=1))
    sessions = [{"session_id": session_id, "status": "complete", "split": "train"}]
    manifest = _split_manifest({session_id: "validation"})
    manifest["session_counts"]["validation"] = 0

    issues = validate_split_manifest(manifest, sessions)

    assert any("does not match session metadata" in issue.message for issue in issues)
    assert any("does not match 1 assignments" in issue.message for issue in issues)


def test_split_manifest_rejects_duplicate_session_records_and_invalid_split() -> None:
    session_id = str(uuid.UUID(int=1))
    session = {"session_id": session_id, "status": "complete", "split": "train"}
    sessions = [session, copy.deepcopy(session)]
    manifest = _split_manifest({session_id: "outside"})

    issues = validate_split_manifest(manifest, sessions)

    assert any("duplicate session_id" in issue.message for issue in issues)
    assert any("unsupported split" in issue.message for issue in issues)


def _v2_vehicle_state_dataset() -> dict:
    dataset = _stage2_dataset()
    session_id = dataset["sessions"][0]["session_id"]
    dataset["frames"] = [_v2_stage2_frame(100, 5.0, session_id=session_id)]
    return dataset


def _v2_research_assessment(
    session_id: str,
    *,
    status: str = "suitable",
    included_refs: list[str] | None = None,
) -> dict:
    return {
        "assessment_id": "assessment-synthetic",
        "session_id": session_id,
        "analysis_id": "analysis-synthetic",
        "analysis_version": "1",
        "criteria_id": "criteria-synthetic",
        "criteria_version": "1",
        "assessment_status": status,
        "evaluated_at_utc": "2026-01-01T00:00:00Z",
        "criteria_results": [],
        "reasons": [],
        "included_refs": included_refs or [],
        "excluded_refs": [],
    }


def _v2_assessment_dataset(
    *,
    status: str = "suitable",
    included_refs: list[str] | None = None,
) -> dict:
    dataset = _v2_vehicle_state_dataset()
    session_id = dataset["sessions"][0]["session_id"]
    if included_refs is None and status == "suitable":
        included_refs = [dataset["frames"][0]["frame_key"]]
    dataset["research_assessments"] = [
        _v2_research_assessment(
            session_id,
            status=status,
            included_refs=included_refs,
        )
    ]
    return dataset


def test_v2_valid_vehicle_state_resolves_to_containing_session_and_frame() -> None:
    dataset = _v2_vehicle_state_dataset()

    assert validate_dataset_v2(dataset) == []


def test_v2_vehicle_state_rejects_missing_session_reference() -> None:
    dataset = _v2_vehicle_state_dataset()
    dataset["frames"][0]["session_id"] = "550e8400-e29b-41d4-a716-446655440099"

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/frames/0/session_id"
        and "unknown vehicle-state session" in issue.message
        for issue in issues
    )


def test_v2_vehicle_state_rejects_frame_key_from_another_sample() -> None:
    dataset = _v2_vehicle_state_dataset()
    dataset["frames"][0]["frame_key"] = "other-session/sequence-1/100"

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/frames/0/frame_key"
        and "must identify this vehicle-state sample" in issue.message
        for issue in issues
    )


def test_v2_vehicle_state_duplicate_sample_identity_is_rejected() -> None:
    dataset = _v2_vehicle_state_dataset()
    dataset["frames"].append(copy.deepcopy(dataset["frames"][0]))

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/frames/1/frame_id"
        and "duplicate vehicle-state sample identity" in issue.message
        for issue in issues
    )


def test_v2_vehicle_state_rejects_inconsistent_speed_metadata() -> None:
    dataset = _v2_vehicle_state_dataset()
    dataset["frames"][0]["vehicle_state"]["measured_speed_kmh"] = 10

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/frames/0/vehicle_state/measured_speed_kmh"
        and "must equal measured_speed_mps" in issue.message
        for issue in issues
    )


def test_v2_vehicle_state_coordinate_frames_remain_consistent_per_session() -> None:
    dataset = _v2_vehicle_state_dataset()
    first = dataset["frames"][0]
    second = _v2_stage2_frame(101, 5.05, session_id=first["session_id"])
    first["vehicle_state"]["acceleration"] = {
        "vector": {"x": 0.0, "y": 0.0, "z": 0.0},
        "coordinate_frame": "world",
        "units": "m/s^2",
    }
    second["vehicle_state"]["acceleration"] = {
        "vector": {"x": 0.0, "y": 0.0, "z": 0.0},
        "coordinate_frame": "vehicle",
        "units": "m/s^2",
    }
    dataset["frames"].append(second)

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/frames/1/vehicle_state/acceleration/coordinate_frame"
        and "must remain consistent" in issue.message
        for issue in issues
    )


def test_v2_valid_research_assessment_resolves_included_evidence() -> None:
    dataset = _v2_assessment_dataset()

    assert validate_dataset_v2(dataset) == []


def test_v2_suitable_assessment_requires_resolvable_evidence() -> None:
    missing = _v2_assessment_dataset(included_refs=[])
    unresolved = _v2_assessment_dataset(included_refs=["missing-evidence"])

    missing_issues = validate_dataset_v2(missing)
    unresolved_issues = validate_dataset_v2(unresolved)
    assert any(
        issue.path == "/research_assessments/0/included_refs"
        and "requires at least one" in issue.message
        for issue in missing_issues
    )
    assert any(
        "unresolved evidence reference" in issue.message
        for issue in unresolved_issues
    )


def test_v2_research_assessment_rejects_cross_session_evidence() -> None:
    dataset = _v2_assessment_dataset()
    other_session = _v2_stage2_session()
    other_session["session_id"] = "550e8400-e29b-41d4-a716-446655440099"
    other_frame = _v2_stage2_frame(100, 5.0, session_id=other_session["session_id"])
    dataset["sessions"].append(other_session)
    dataset["frames"].append(other_frame)
    dataset["research_assessments"][0]["included_refs"] = [other_frame["frame_key"]]

    issues = validate_dataset_v2(dataset)

    assert any(
        "belongs to a different session" in issue.message
        for issue in issues
    )


def test_v2_duplicate_research_assessment_ids_are_rejected() -> None:
    dataset = _v2_assessment_dataset()
    dataset["research_assessments"].append(
        copy.deepcopy(dataset["research_assessments"][0])
    )

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/research_assessments/1/assessment_id"
        and "duplicate assessment_id" in issue.message
        for issue in issues
    )


def test_v2_invalid_research_assessment_status_is_rejected() -> None:
    dataset = _v2_assessment_dataset(status="pending")

    issues = validate_dataset_v2(dataset)

    assert any(
        issue.path == "/research_assessments/0/assessment_status"
        for issue in issues
    )


@pytest.mark.parametrize("status", ["not_assessed", "unsuitable", "indeterminate"])
def test_v2_non_suitable_assessment_states_are_not_promoted(status: str) -> None:
    dataset = _v2_assessment_dataset(status=status, included_refs=[])

    assert validate_dataset_v2(dataset) == []


def test_v2_suitable_assessment_cannot_use_non_valid_vehicle_state_frame() -> None:
    dataset = _v2_assessment_dataset()
    dataset["frames"][0]["quality_status"] = "incomplete"

    issues = validate_dataset_v2(dataset)

    assert any(
        "frame that is not marked valid" in issue.message
        for issue in issues
    )


def _v2_full_integrity_dataset() -> dict:
    dataset = _v2_flow_evidence_dataset()
    session = dataset["sessions"][0]
    session_id = session["session_id"]
    session["status"] = "complete"
    session["ended_at_utc"] = "2026-01-01T00:01:00Z"
    session["simulation_end_frame_id"] = 101
    session["simulation_end_timestamp_s"] = 5.05
    session["split"] = "train"
    session["current_finalization_id"] = "finalization-synthetic"
    dataset["session_finalizations"] = [
        {
            "finalization_id": "finalization-synthetic",
            "session_id": session_id,
            "finalized_at_utc": "2026-01-01T00:01:00Z",
            "revision": 1,
            "policy_id": "policy-synthetic",
            "policy_version": "1",
            "technical_status": "passed",
            "required_check_ids": ["check-synthetic"],
            "checks": [
                {
                    "check_id": "check-synthetic",
                    "status": "passed",
                    "failure_reasons": [],
                    "evidence_refs": [],
                    "expected_count": None,
                    "observed_count": None,
                }
            ],
            "failure_reasons": [],
            "supersedes_finalization_id": None,
        }
    ]
    first_frame = dataset["frames"][0]
    experiment = _latency_experiment(75)
    experiment.update(
        source_sample_refs=[
            {
                "kind": "frame",
                "session_id": session_id,
                "frame_ref": first_frame["frame_key"],
                "pair_ref": None,
            }
        ],
        measured_latency_ms=75,
        inherited_split="train",
        result_status="complete",
    )
    dataset["latency_experiments"] = [experiment]
    dataset["research_assessments"] = [
        _v2_research_assessment(
            session_id,
            status="suitable",
            included_refs=[first_frame["frame_key"]],
        )
    ]
    return dataset


def test_v2_final_integrated_validator_accepts_complete_fixture() -> None:
    dataset = _v2_full_integrity_dataset()
    session_id = dataset["sessions"][0]["session_id"]
    split_manifest = _split_manifest({session_id: "train"})

    report = validate_final_dataset_v2(dataset, split_manifest)

    assert report.result == "valid"
    assert report.issues == ()
    assert report.failed_categories == ()
    assert report.unassessed_categories == ()


def test_v2_final_integrated_validator_includes_stage2a_schedule_failure() -> None:
    dataset = _v2_full_integrity_dataset()
    schedule = _v2_stage2_schedule()
    schedule["sensor_id"] = "sensor-not-in-session"
    dataset["sensor_schedules"] = [schedule]

    report = validate_final_dataset_v2(dataset)

    assert report.result == "invalid"
    assert "sensor_schedules" in report.failed_categories
    assert any("not in session sensor_inventory" in issue.message for issue in report.issues)


def test_v2_final_integrated_validator_checks_finalization_references() -> None:
    dataset = _v2_full_integrity_dataset()
    dataset["session_finalizations"][0]["session_id"] = (
        "550e8400-e29b-41d4-a716-446655440099"
    )

    report = validate_final_dataset_v2(dataset)

    assert report.result == "invalid"
    assert "session_finalizations" in report.failed_categories
    assert any("unknown session reference" in issue.message for issue in report.issues)


def test_v2_final_integrated_validator_checks_flow_evidence() -> None:
    dataset = _v2_full_integrity_dataset()
    dataset["flow_validation_records"][0]["rgb_pair_ref"] = "missing-pair"

    report = validate_final_dataset_v2(dataset)

    assert report.result == "invalid"
    assert "flow_validation_records" in report.failed_categories
    assert any("unknown RGB pair" in issue.message for issue in report.issues)


def test_v2_final_integrated_validator_checks_latency_and_split_metadata() -> None:
    dataset = _v2_full_integrity_dataset()
    dataset["latency_experiments"][0]["inherited_split"] = "validation"
    session_id = dataset["sessions"][0]["session_id"]
    split_manifest = _split_manifest({session_id: "test"})

    report = validate_final_dataset_v2(dataset, split_manifest)

    assert report.result == "invalid"
    assert "latency_experiments" in report.failed_categories
    assert "assignments" in report.failed_categories


def test_v2_final_integrated_validator_checks_vehicle_state_and_assessment() -> None:
    dataset = _v2_full_integrity_dataset()
    dataset["frames"][0]["vehicle_state"]["measured_speed_kmh"] = 99
    dataset["research_assessments"][0]["included_refs"] = ["missing-evidence"]

    report = validate_final_dataset_v2(dataset)

    assert report.result == "invalid"
    assert "frames" in report.failed_categories
    assert "research_assessments" in report.failed_categories


def test_v2_final_integrated_validator_aggregates_simultaneous_failures() -> None:
    dataset = _v2_full_integrity_dataset()
    schedule = _v2_stage2_schedule()
    schedule["sensor_id"] = "sensor-not-in-session"
    dataset["sensor_schedules"] = [schedule]
    dataset["flow_validation_records"][0]["rgb_pair_ref"] = "missing-pair"
    dataset["research_assessments"][0]["included_refs"] = ["missing-evidence"]

    report = validate_final_dataset_v2(dataset)

    assert report.result == "invalid"
    assert {
        "sensor_schedules",
        "flow_validation_records",
        "research_assessments",
    }.issubset(report.failed_categories)
    assert len(report.issues) >= 3


def test_v2_final_report_preserves_incomplete_and_not_assessed_states() -> None:
    dataset = _minimal_v2_dataset()
    session = _v2_stage2_session()
    session["status"] = "incomplete"
    session["status_reasons"] = ["Synthetic incomplete fixture"]
    session["ended_at_utc"] = "2026-01-01T00:01:00Z"
    session["simulation_end_frame_id"] = 100
    session["simulation_end_timestamp_s"] = 5.0
    session["current_finalization_id"] = "finalization-incomplete"
    dataset["sessions"] = [session]
    dataset["session_finalizations"] = [
        {
            "finalization_id": "finalization-incomplete",
            "session_id": session["session_id"],
            "finalized_at_utc": "2026-01-01T00:01:00Z",
            "revision": 1,
            "policy_id": "policy-synthetic",
            "policy_version": "1",
            "technical_status": "incomplete",
            "required_check_ids": ["check-synthetic"],
            "checks": [
                {
                    "check_id": "check-synthetic",
                    "status": "not_assessed",
                    "failure_reasons": [],
                    "evidence_refs": [],
                    "expected_count": None,
                    "observed_count": None,
                }
            ],
            "failure_reasons": ["Synthetic incomplete fixture"],
            "supersedes_finalization_id": None,
        }
    ]
    dataset["research_assessments"] = [
        _v2_research_assessment(
            session["session_id"],
            status="not_assessed",
            included_refs=[],
        )
    ]

    report = validate_final_dataset_v2(dataset)

    assert report.result == "valid"
    assert report.unassessed_categories == ("split_manifest",)
    assert any(
        state.field == "status" and state.value == "incomplete"
        for state in report.record_states
    )
    assert any(
        state.field == "assessment_status" and state.value == "not_assessed"
        for state in report.record_states
    )
    assert any(
        state.field == "status" and state.value == "not_assessed"
        for state in report.record_states
    )


def test_v2_individual_stage_validators_remain_usable() -> None:
    dataset = _v2_full_integrity_dataset()
    session_id = dataset["sessions"][0]["session_id"]
    split_manifest = _split_manifest({session_id: "train"})

    assert validate_dataset_v2(dataset) == []
    assert validate_split_manifest(split_manifest, dataset["sessions"]) == []
    assert validate_final_dataset_v2(dataset, split_manifest).result == "valid"

