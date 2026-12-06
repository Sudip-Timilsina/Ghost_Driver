"""Offline tests for the temporal-convention diagnostic utilities."""

from __future__ import annotations

import copy
import json
import queue
import sys
import threading
from types import ModuleType
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import cv2

from research_dataset.diagnostics.optical_flow_temporal_convention import (
    optical_flow_temporal_diagnostic as diagnostic,
)


def test_decode_optical_flow_preserves_little_endian_xy_values() -> None:
    expected = np.array([[[0.25, -0.5], [1.25, 2.0]]], dtype="<f4")

    decoded = diagnostic.decode_optical_flow(expected.tobytes(), width=2, height=1)

    assert decoded.dtype == np.float32
    assert decoded.shape == (1, 2, 2)
    np.testing.assert_array_equal(decoded, expected)


@pytest.mark.parametrize(
    ("raw_data", "width", "height"),
    [
        (b"\x00", 2, 1),
        (np.array([[[np.nan, 0.0]]], dtype="<f4").tobytes(), 1, 1),
    ],
)
def test_decode_optical_flow_rejects_malformed_or_nonfinite_data(
    raw_data: bytes,
    width: int,
    height: int,
) -> None:
    with pytest.raises(ValueError):
        diagnostic.decode_optical_flow(raw_data, width, height)


def test_intrinsics_project_known_carla_camera_point() -> None:
    intrinsics = diagnostic.camera_intrinsics(1280, 720, 90.0)

    pixels, valid = diagnostic.project_camera_points(
        np.array([[20.0, 10.0, 5.0]]),
        intrinsics,
    )

    assert valid.tolist() == [True]
    np.testing.assert_allclose(pixels[0], [960.0, 200.0], atol=1e-10)


def test_projection_marks_points_behind_camera_invalid() -> None:
    intrinsics = diagnostic.camera_intrinsics(1280, 720, 90.0)

    pixels, valid = diagnostic.project_camera_points(
        np.array([[-1.0, 0.0, 0.0]]),
        intrinsics,
    )

    assert valid.tolist() == [False]
    assert np.isnan(pixels[0]).all()


def test_target_geometry_gives_known_lateral_pixel_displacement() -> None:
    intrinsics = diagnostic.camera_intrinsics(1280, 720, 90.0)
    start_target = np.eye(4)
    start_target[0, 3] = 20.0
    end_target = start_target.copy()
    end_target[1, 3] = 0.1

    displacement, valid = diagnostic.target_center_displacement_px(
        [0.0, 0.0, 0.0],
        start_target,
        end_target,
        np.eye(4),
        np.eye(4),
        intrinsics,
    )

    assert valid
    np.testing.assert_allclose(displacement, [3.2, 0.0], atol=1e-10)


def test_compare_vectors_keeps_direction_and_two_magnitude_hypotheses() -> None:
    comparison = diagnostic.compare_vectors([3.2, 0.0], [3.2, 0.0], 0.05)

    assert comparison["direction_cosine"] == pytest.approx(1.0)
    assert comparison["magnitude_ratio_to_displacement"] == pytest.approx(1.0)
    assert comparison["magnitude_ratio_to_rate"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("flow_magnitudes", "label"),
    [
        ([3.2, 6.4], "normalized_displacement_per_capture"),
        ([64.0, 64.0], "normalized_pixels_per_second"),
    ],
)
def test_classification_requires_both_timestep_summaries(
    flow_magnitudes: list[float],
    label: str,
) -> None:
    summaries = []
    for delta, displacement, flow_magnitude in zip(
        (0.05, 0.1),
        (3.2, 6.4),
        flow_magnitudes,
    ):
        sample = {
            "flow_magnitude_unassigned_units": flow_magnitude,
            "rgb_valid": True,
            "rgb_landmark_count": 24,
            "rgb_tracking_success_ratio": 0.8,
            "rgb_displacement_px": [displacement, 0.0],
            "geometric_displacement_px": [displacement, 0.0],
            "commanded_displacement_px": [displacement, 0.0],
        }
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": {"passed": True},
                "interval_evidence": {
                    interval: {
                        "steady_motion_samples": [dict(sample) for _ in range(4)]
                    }
                    for interval in (
                        "candidate_previous_to_current",
                        "candidate_current_to_next",
                    )
                },
            }
        )

    result = diagnostic.classify_temporal_basis(summaries, 0.2)

    assert result["label"] == label
    assert set(result["candidate_interval_results"]) == {
        "candidate_previous_to_current",
        "candidate_current_to_next",
    }


def test_classification_stays_unresolved_without_both_configurations() -> None:
    result = diagnostic.classify_temporal_basis([], 0.2)

    assert result["label"] == "UNRESOLVED"


def _preflight_test_config() -> diagnostic.DiagnosticConfig:
    return diagnostic.DiagnosticConfig(
        width=100,
        height=100,
        minimum_target_bbox_area_fraction=0.1,
        minimum_preflight_landmarks=20,
        rgb_displacement_absolute_tolerance_px=0.1,
    )


def _valid_landmark_result() -> dict[str, Any]:
    return {
        "valid": True,
        "source_landmark_count": 30,
        "tracked_landmark_count": 24,
        "tracking_success_ratio": 0.8,
    }


def _evaluate_preflight(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "config": _preflight_test_config(),
        "image_shape": (100, 100),
        "still_target_pose_stable": True,
        "visible_target_bbox": (10, 10, 40, 40),
        "visible_target_pixel_count": 1200,
        "landmark_result": _valid_landmark_result(),
        "measured_rgb_displacement_px": [10.0, 0.0],
        "commanded_displacement_px": [10.0, 0.0],
        "geometric_displacement_px": [10.0, 0.0],
    }
    values.update(overrides)
    return diagnostic.evaluate_preflight(**values)


def test_preflight_rejects_invisible_target() -> None:
    result = _evaluate_preflight(
        visible_target_bbox=None,
        visible_target_pixel_count=0,
    )

    assert not result["passed"]
    assert "target_visible" in result["failed_checks"]


def test_preflight_rejects_target_motion_during_still_samples() -> None:
    result = _evaluate_preflight(still_target_pose_stable=False)

    assert not result["passed"]
    assert "target_stationary_during_still_frames" in result["failed_checks"]


def test_preflight_rejects_insufficient_visible_area() -> None:
    result = _evaluate_preflight(
        visible_target_bbox=(1, 1, 10, 10),
        visible_target_pixel_count=50,
    )

    assert not result["passed"]
    assert "visible_target_area" in result["failed_checks"]


def test_preflight_rejects_insufficient_landmarks() -> None:
    result = _evaluate_preflight(
        landmark_result={
            "valid": False,
            "source_landmark_count": 12,
            "tracked_landmark_count": 8,
            "tracking_success_ratio": 0.67,
        }
    )

    assert not result["passed"]
    assert "sufficient_landmarks" in result["failed_checks"]


def test_preflight_rejects_poor_rgb_tracking_success_ratio() -> None:
    landmarks = _valid_landmark_result()
    landmarks["tracking_success_ratio"] = 0.4
    result = _evaluate_preflight(landmark_result=landmarks)

    assert not result["passed"]
    assert "tracking_success_ratio" in result["failed_checks"]


def test_preflight_rejects_rgb_displacement_inconsistent_with_command() -> None:
    result = _evaluate_preflight(
        measured_rgb_displacement_px=[-10.0, 0.0],
    )

    assert not result["passed"]
    assert "rgb_matches_commanded_displacement" in result["failed_checks"]


def test_preflight_rejects_rgb_displacement_inconsistent_with_geometry() -> None:
    result = _evaluate_preflight(
        geometric_displacement_px=[0.0, 10.0],
    )

    assert not result["passed"]
    assert "rgb_matches_geometric_displacement" in result["failed_checks"]


def test_flow_geometry_magnitude_cannot_classify_when_rgb_evidence_is_invalid() -> None:
    summaries = []
    for delta, displacement, flow_magnitude in (
        (0.05, 3.2, 3.2),
        (0.1, 6.4, 6.4),
    ):
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": {"passed": True},
                "interval_evidence": {
                    "candidate_previous_to_current": {
                        "steady_motion_samples": [
                            {
                                "flow_magnitude_unassigned_units": flow_magnitude,
                                "rgb_valid": False,
                                "rgb_landmark_count": 0,
                                "rgb_tracking_success_ratio": 0.0,
                                "rgb_displacement_px": None,
                                "geometric_displacement_px": [displacement, 0.0],
                                "commanded_displacement_px": [displacement, 0.0],
                            }
                            for _ in range(4)
                        ]
                    },
                    "candidate_current_to_next": {"steady_motion_samples": []},
                },
            }
        )

    result = diagnostic.classify_temporal_basis(summaries, 0.2)

    assert result["label"] == "UNRESOLVED"
    assert "0 valid steady RGB samples" in result["candidate_interval_results"][
        "candidate_previous_to_current"
    ]["reason"]


def test_valid_rgb_preflight_with_inconsistent_flow_units_remains_unresolved() -> None:
    summaries = []
    for delta, displacement, flow_magnitude in (
        (0.05, 3.2, 9.0),
        (0.1, 6.4, 7.0),
    ):
        sample = {
            "flow_magnitude_unassigned_units": flow_magnitude,
            "rgb_valid": True,
            "rgb_landmark_count": 25,
            "rgb_tracking_success_ratio": 0.75,
            "rgb_displacement_px": [displacement, 0.0],
            "geometric_displacement_px": [displacement, 0.0],
            "commanded_displacement_px": [displacement, 0.0],
        }
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": {"passed": True},
                "interval_evidence": {
                    interval: {"steady_motion_samples": [dict(sample) for _ in range(4)]}
                    for interval in (
                        "candidate_previous_to_current",
                        "candidate_current_to_next",
                    )
                },
            }
        )

    result = diagnostic.classify_temporal_basis(summaries, 0.2)

    assert result["label"] == "UNRESOLVED"
    assert result["reason"] == "Insufficient or contradictory RGB-validated evidence"


def test_successful_preflight_passes_all_gates() -> None:
    result = _evaluate_preflight()

    assert result["passed"]
    assert result["failed_checks"] == []


def test_rgb_change_mask_finds_visible_motion_only_inside_search_region() -> None:
    still = np.zeros((20, 20, 3), dtype=np.uint8)
    moved = still.copy()
    moved[5:10, 6:12] = 255
    search = np.zeros((20, 20), dtype=bool)
    search[2:15, 2:15] = True

    changed, bbox = diagnostic.build_rgb_change_mask(still, moved, search, threshold=12)

    assert bbox is not None
    assert bbox[0] >= 2 and bbox[1] >= 2
    assert np.count_nonzero(changed) > 0
    assert not changed[1, 1]


def test_classification_requires_minimum_steady_motion_sample_count() -> None:
    summaries = []
    for delta, displacement, flow_magnitude in (
        (0.05, 3.2, 3.2),
        (0.1, 6.4, 6.4),
    ):
        sample = {
            "flow_magnitude_unassigned_units": flow_magnitude,
            "rgb_valid": True,
            "rgb_landmark_count": 24,
            "rgb_tracking_success_ratio": 0.8,
            "rgb_displacement_px": [displacement, 0.0],
            "geometric_displacement_px": [displacement, 0.0],
            "commanded_displacement_px": [displacement, 0.0],
        }
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": {"passed": True},
                "interval_evidence": {
                    "candidate_previous_to_current": {
                        "steady_motion_samples": [sample, sample, sample]
                    },
                    "candidate_current_to_next": {
                        "steady_motion_samples": [sample, sample, sample]
                    },
                },
            }
        )

    result = diagnostic.classify_temporal_basis(summaries, 0.2)

    assert result["label"] == "UNRESOLVED"


def test_failed_preflight_skips_full_motion_schedule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = tmp_path / "config_A"
    config_dir.mkdir()
    world_settings = SimpleNamespace(
        synchronous_mode=False,
        fixed_delta_seconds=None,
        substepping=False,
    )
    world = SimpleNamespace(
        get_settings=lambda: world_settings,
        apply_settings=lambda settings: None,
    )
    monkeypatch.setattr(
        diagnostic,
        "_spawn_attached_sensors",
        lambda *_args, **_kwargs: ({}, {"rgb": queue.Queue(), "flow": queue.Queue()}),
    )
    monkeypatch.setattr(
        diagnostic,
        "_run_visual_preflight",
        lambda *_args, **_kwargs: {
            "passed": False,
            "status": "INVALID",
            "failed_checks": ["target_visible"],
        },
    )

    def unexpected_schedule(*_args: Any, **_kwargs: Any) -> list[tuple[str, float]]:
        raise AssertionError("Full schedule must not run after failed preflight")

    monkeypatch.setattr(diagnostic, "build_motion_schedule", unexpected_schedule)
    result = diagnostic._collect_configuration(
        world=world,
        carla=object(),
        vehicle=object(),
        target=object(),
        camera_mount_transform=object(),
        target_corners_local=np.zeros((4, 3)),
        target_center_local=np.zeros(3),
        front_x=0.0,
        config=diagnostic.DiagnosticConfig(),
        directories={"config_A": config_dir},
        label="A",
        fixed_delta_seconds=0.05,
        owned_actors=[],
    )

    assert result["status"] == "INVALID"
    assert result["preflight"]["failed_checks"] == ["target_visible"]
    assert result["temporal_basis_assessment"]["label"] == "UNRESOLVED"


def test_preflight_only_mode_stops_after_successful_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = tmp_path / "config_A"
    config_dir.mkdir()
    settings = SimpleNamespace(
        synchronous_mode=False,
        fixed_delta_seconds=None,
        substepping=False,
    )
    world = SimpleNamespace(
        get_settings=lambda: settings,
        apply_settings=lambda _settings: None,
    )
    preflight = {
        "passed": True,
        "status": "VALID",
        "sample_rows": [{"timestamp": 1.0}],
    }
    monkeypatch.setattr(
        diagnostic,
        "_spawn_attached_sensors",
        lambda *_args, **_kwargs: ({}, {"rgb": queue.Queue(), "flow": queue.Queue()}),
    )
    monkeypatch.setattr(
        diagnostic,
        "_run_visual_preflight",
        lambda *_args, **_kwargs: preflight,
    )

    def unexpected_schedule(*_args: Any, **_kwargs: Any) -> list[tuple[str, float]]:
        raise AssertionError("Preflight-only mode must not run the full schedule")

    monkeypatch.setattr(diagnostic, "build_motion_schedule", unexpected_schedule)
    result = diagnostic._collect_configuration(
        world=world,
        carla=object(),
        vehicle=object(),
        target=object(),
        camera_mount_transform=object(),
        target_corners_local=np.zeros((4, 3)),
        target_center_local=np.zeros(3),
        front_x=0.0,
        config=diagnostic.DiagnosticConfig(preflight_only=True),
        directories={"config_A": config_dir},
        label="A",
        fixed_delta_seconds=0.05,
        owned_actors=[],
        preflight_only=True,
    )

    assert result["status"] == "PREFLIGHT_COMPLETE"
    assert result["temporal_basis_assessment"]["label"] == "UNRESOLVED"


def test_rgb_valid_preflight_and_steady_samples_allow_classification() -> None:
    preflight = _evaluate_preflight()
    summaries = []
    for delta, displacement, flow_magnitude in (
        (0.05, 3.2, 3.2),
        (0.1, 6.4, 6.4),
    ):
        sample = {
            "flow_magnitude_unassigned_units": flow_magnitude,
            "rgb_valid": True,
            "rgb_landmark_count": 24,
            "rgb_tracking_success_ratio": 0.8,
            "rgb_displacement_px": [displacement, 0.0],
            "geometric_displacement_px": [displacement, 0.0],
            "commanded_displacement_px": [displacement, 0.0],
        }
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": preflight,
                "interval_evidence": {
                    interval: {"steady_motion_samples": [dict(sample) for _ in range(4)]}
                    for interval in (
                        "candidate_previous_to_current",
                        "candidate_current_to_next",
                    )
                },
            }
        )

    result = diagnostic.classify_temporal_basis(summaries, 0.2)

    assert result["label"] == "normalized_displacement_per_capture"


def test_flow_direction_is_reported_separately_from_unit_classification() -> None:
    summaries = []
    for delta, displacement, flow_magnitude in (
        (0.05, 3.2, 3.2),
        (0.1, 6.4, 6.4),
    ):
        sample = {
            "flow_magnitude_unassigned_units": flow_magnitude,
            "flow_vector_xy_unassigned_units": [-flow_magnitude, 0.0],
            "rgb_valid": True,
            "rgb_landmark_count": 24,
            "rgb_tracking_success_ratio": 0.8,
            "rgb_displacement_px": [displacement, 0.0],
            "geometric_displacement_px": [displacement, 0.0],
            "commanded_displacement_px": [displacement, 0.0],
        }
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": {"passed": True},
                "interval_evidence": {
                    interval: {"steady_motion_samples": [dict(sample) for _ in range(4)]}
                    for interval in (
                        "candidate_previous_to_current",
                        "candidate_current_to_next",
                    )
                },
            }
        )

    unit_result = diagnostic.classify_temporal_basis(summaries, 0.2)
    direction_result = diagnostic._interval_direction_summary(
        [
            {
                "phase": "move_positive",
                "candidate_previous_to_current": {
                    "geometric_reference": {"direction_cosine": -1.0}
                },
                "candidate_current_to_next": None,
            }
        ]
    )

    assert unit_result["label"] == "normalized_displacement_per_capture"
    assert unit_result["unit_classification_uses_flow_direction"] is False
    assert (
        direction_result["candidate_previous_to_current"]["direction_result"]
        == "opposite_direction"
    )


def test_rgb_direction_conflict_with_geometry_blocks_unit_classification() -> None:
    summaries = []
    for delta, displacement, flow_magnitude in (
        (0.05, 3.2, 3.2),
        (0.1, 6.4, 6.4),
    ):
        sample = {
            "flow_magnitude_unassigned_units": flow_magnitude,
            "rgb_valid": True,
            "rgb_landmark_count": 25,
            "rgb_tracking_success_ratio": 0.8,
            "rgb_displacement_px": [-displacement, 0.0],
            "geometric_displacement_px": [displacement, 0.0],
            "commanded_displacement_px": [displacement, 0.0],
        }
        summaries.append(
            {
                "configuration": "A" if delta == 0.05 else "B",
                "fixed_delta_seconds": delta,
                "preflight": {"passed": True},
                "interval_evidence": {
                    interval: {"steady_motion_samples": [dict(sample) for _ in range(4)]}
                    for interval in (
                        "candidate_previous_to_current",
                        "candidate_current_to_next",
                    )
                },
            }
        )

    result = diagnostic.classify_temporal_basis(summaries, 0.2)

    assert result["label"] == "UNRESOLVED"


class _FakeTransform:
    def __init__(self) -> None:
        self.location = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.rotation = SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0)

    def get_matrix(self) -> list[list[float]]:
        return np.eye(4, dtype=np.float64).tolist()


class _FakeSensor:
    def __init__(self) -> None:
        self.is_alive = True
        self.callback: Any = None
        self.stop_calls = 0

    def listen(self, callback: Any) -> None:
        self.callback = callback

    def stop(self) -> None:
        self.stop_calls += 1

    def emit(self, measurement: Any) -> None:
        assert self.callback is not None
        self.callback(measurement)


class _FakeWorld:
    def __init__(
        self,
        first_frame: int,
        first_timestamp: float,
        delta: float,
        actions: dict[int, list[tuple[_FakeSensor, Any]]] | None = None,
    ) -> None:
        self.frame = first_frame
        self.timestamp = first_timestamp
        self.delta = delta
        self.actions = actions or {}
        self.tick_calls = 0

    def tick(self, _timeout_seconds: float) -> int:
        self.frame += 1
        self.timestamp += self.delta
        self.tick_calls += 1
        for sensor, measurement in self.actions.get(self.frame, []):
            sensor.emit(measurement)
        return self.frame

    def get_snapshot(self) -> Any:
        return SimpleNamespace(
            frame=self.frame,
            timestamp=SimpleNamespace(elapsed_seconds=self.timestamp),
        )


def _sync_measurement(frame: int, timestamp: float) -> Any:
    return SimpleNamespace(
        frame=frame,
        timestamp=timestamp,
        raw_data=f"raw-{frame}".encode("ascii"),
        transform=_FakeTransform(),
        width=1,
        height=1,
        fov=90.0,
    )


def _sync_test_setup(
    tmp_path: Path,
    actions: dict[int, list[tuple[_FakeSensor, Any]]] | None = None,
) -> tuple[
    diagnostic.SensorCallbackRecorder,
    dict[str, _FakeSensor],
    dict[str, dict[int, diagnostic.SensorMeasurementEvent]],
    _FakeWorld,
    Any,
]:
    delta = 0.05
    expected_frame = 101
    expected_timestamp = 5.05
    recorder = diagnostic.SensorCallbackRecorder(tmp_path)
    sensors = {"rgb": _FakeSensor(), "flow": _FakeSensor()}
    for name, sensor in sensors.items():
        recorder.listen(name, sensor)
    pending: dict[str, dict[int, diagnostic.SensorMeasurementEvent]] = {
        "rgb": {},
        "flow": {},
    }
    world = _FakeWorld(
        expected_frame,
        expected_timestamp,
        delta,
        actions,
    )
    target = SimpleNamespace(get_transform=lambda: _FakeTransform())
    return recorder, sensors, pending, world, target


def test_sensor_spawning_uses_every_world_step_before_first_tick(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    blueprints: dict[str, Any] = {}

    class Blueprint:
        def __init__(self, blueprint_id: str) -> None:
            self.blueprint_id = blueprint_id
            self.attributes: dict[str, str] = {}

        def set_attribute(self, name: str, value: str) -> None:
            self.attributes[name] = value

    class BlueprintLibrary:
        def find(self, blueprint_id: str) -> Blueprint:
            blueprints[blueprint_id] = Blueprint(blueprint_id)
            return blueprints[blueprint_id]

    class TrackingSensor(_FakeSensor):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def listen(self, callback: Any) -> None:
            events.append(f"listen:{self.name}")
            super().listen(callback)

    sensors_by_id = {
        diagnostic.RGB_BLUEPRINT: TrackingSensor("rgb"),
        diagnostic.FLOW_BLUEPRINT: TrackingSensor("flow"),
    }

    class World:
        def get_blueprint_library(self) -> BlueprintLibrary:
            return BlueprintLibrary()

        def spawn_actor(self, blueprint: Blueprint, *_args: Any, **_kwargs: Any) -> Any:
            events.append(f"spawn:{blueprint.blueprint_id}")
            return sensors_by_id[blueprint.blueprint_id]

    carla = SimpleNamespace(AttachmentType=SimpleNamespace(Rigid=object()))
    recorder = diagnostic.SensorCallbackRecorder(tmp_path)
    diagnostic._spawn_attached_sensors(
        World(),
        carla,
        object(),
        object(),
        diagnostic.DiagnosticConfig(),
        fixed_delta_seconds=0.05,
        owned_actors=[],
        recorder=recorder,
    )

    assert [
        blueprints[blueprint_id].attributes["sensor_tick"]
        for blueprint_id in (diagnostic.RGB_BLUEPRINT, diagnostic.FLOW_BLUEPRINT)
    ] == ["0.0", "0.0"]
    assert events == [
        f"spawn:{diagnostic.RGB_BLUEPRINT}",
        "listen:rgb",
        f"spawn:{diagnostic.FLOW_BLUEPRINT}",
        "listen:flow",
    ]


def _scheduled_context(frame: int, timestamp: float) -> dict[str, Any]:
    return {
        "frame_id": frame,
        "timestamp": timestamp,
        "phase": "test",
        "target_lateral_offset_command_m": 0.0,
    }


def _resolve_test_capture(
    recorder: diagnostic.SensorCallbackRecorder,
    sensors: dict[str, _FakeSensor],
    pending: dict[str, dict[int, diagnostic.SensorMeasurementEvent]],
    world: _FakeWorld,
    target: Any,
    contexts: list[dict[str, Any]] | None = None,
) -> dict[int, tuple[diagnostic.SensorMeasurementEvent, diagnostic.SensorMeasurementEvent]]:
    return diagnostic._resolve_scheduled_pairs(
        world=world,
        config=diagnostic.DiagnosticConfig(
            sensor_timeout_seconds=0.2,
            connection_timeout_seconds=1.0,
            timestamp_tolerance_seconds=1e-5,
        ),
        fixed_delta_seconds=0.05,
        sensors=sensors,
        recorder=recorder,
        pending=pending,
        scheduled_contexts=contexts or [_scheduled_context(101, 5.05)],
        target=target,
    )


def test_delayed_rgb_callback_is_paired_by_its_actual_frame_and_pumps_world(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    sensors["flow"].emit(_sync_measurement(101, 5.05))
    world.actions[102] = [(sensors["rgb"], _sync_measurement(101, 5.05))]

    pairs = _resolve_test_capture(recorder, sensors, pending, world, target)

    assert set(pairs) == {101}
    assert pairs[101][0].frame_id == 101
    assert world.tick_calls == 1
    assert recorder.latest_world_frame == 102
    sync_records = [
        json.loads(line)
        for line in recorder.log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert any(item.get("event") == "world_tick" for item in sync_records)


def test_finalization_detects_duplicate_arriving_after_pair_resolution(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    sensors["rgb"].emit(_sync_measurement(101, 5.05))
    sensors["flow"].emit(_sync_measurement(101, 5.05))
    _resolve_test_capture(recorder, sensors, pending, world, target)

    sensors["rgb"].emit(_sync_measurement(101, 5.05))

    with pytest.raises(diagnostic.DiagnosticError, match="duplicate_expected_frame_ids"):
        recorder.finalize(pending)
    with pytest.raises(diagnostic.DiagnosticError, match="Callback finalization failed"):
        recorder.assert_finalized_integrity()
    assert recorder._final_summary is not None
    assert recorder._final_summary["status"] == "FAILED"


def test_late_duplicate_prevents_configuration_success_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = diagnostic.SensorCallbackRecorder(tmp_path)
    sensors = {"rgb": _FakeSensor(), "flow": _FakeSensor()}

    def recorder_factory(
        _config_dir: Path,
        max_pending_callback_events: int,
    ) -> diagnostic.SensorCallbackRecorder:
        assert max_pending_callback_events == 8
        return recorder

    def completed_impl(
        _world: Any,
        _carla: Any,
        _vehicle: Any,
        _target: Any,
        _camera_mount_transform: Any,
        _target_corners_local: Any,
        _target_center_local: Any,
        _front_x: float,
        _config: diagnostic.DiagnosticConfig,
        _directories: Any,
        _label: str,
        _fixed_delta_seconds: float,
        _owned_actors: list[Any],
        recorder_arg: diagnostic.SensorCallbackRecorder,
        pending: dict[str, dict[int, diagnostic.SensorMeasurementEvent]],
        _preflight_only: bool,
    ) -> dict[str, Any]:
        recorder_arg.expected_frame_ids.add(101)
        for name, sensor in sensors.items():
            recorder_arg.listen(name, sensor)
            sensor.emit(_sync_measurement(101, 5.05))
        recorder_arg.drain_into(pending)
        pending["rgb"].pop(101)
        pending["flow"].pop(101)
        sensors["rgb"].emit(_sync_measurement(101, 5.05))
        return {
            "status": "PREFLIGHT_COMPLETE",
            "temporal_basis_assessment": {"label": "UNRESOLVED"},
        }

    monkeypatch.setattr(diagnostic, "SensorCallbackRecorder", recorder_factory)
    monkeypatch.setattr(diagnostic, "_collect_configuration_impl", completed_impl)

    with pytest.raises(diagnostic.DiagnosticError, match="duplicate_expected_frame_ids"):
        diagnostic._collect_configuration(
            None,
            None,
            None,
            None,
            None,
            np.empty((0, 3)),
            np.zeros(3),
            0.0,
            diagnostic.DiagnosticConfig(),
            {"config_A": tmp_path},
            "A",
            0.05,
            [],
        )


def test_callback_during_finalization_is_archived_and_tracked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, sensors, pending, _world, _target = _sync_test_setup(tmp_path)
    callback_started = threading.Event()
    finalization_started = threading.Event()
    release_callback = threading.Event()
    original = recorder._record_received_callback
    original_stop = sensors["rgb"].stop

    def delayed_record(*args: Any, **kwargs: Any) -> None:
        callback_started.set()
        assert release_callback.wait(timeout=1.0)
        original(*args, **kwargs)

    def signal_finalization_start() -> None:
        finalization_started.set()
        original_stop()

    monkeypatch.setattr(recorder, "_record_received_callback", delayed_record)
    monkeypatch.setattr(sensors["rgb"], "stop", signal_finalization_start)
    finalization_result: list[dict[str, Any]] = []
    finalization_thread = threading.Thread(
        target=lambda: finalization_result.append(recorder.finalize(pending))
    )
    finalization_thread.start()
    assert finalization_started.wait(timeout=1.0)
    callback_thread = threading.Thread(
        target=sensors["rgb"].emit,
        args=(_sync_measurement(101, 5.05),),
    )
    callback_thread.start()
    assert callback_started.wait(timeout=1.0)
    release_callback.set()
    callback_thread.join(timeout=1.0)
    finalization_thread.join(timeout=1.0)

    assert not callback_thread.is_alive()
    assert not finalization_thread.is_alive()
    assert finalization_result[0]["late_during_finalization_count"] == 1
    assert len(list((tmp_path / "callback_raw" / "rgb").glob("*.bgra"))) == 1


def test_callback_after_recorder_closure_is_reported_as_integrity_failure(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, _world, _target = _sync_test_setup(tmp_path)
    recorder.finalize(pending)

    sensors["rgb"].emit(_sync_measurement(101, 5.05))

    assert len(list((tmp_path / "callback_raw" / "rgb").glob("*.bgra"))) == 1
    with pytest.raises(diagnostic.DiagnosticError, match="arrived after recorder closure"):
        recorder.assert_finalized_integrity()


def test_callback_queue_limit_preserves_raw_data_and_overflow_fails_cleanup(
    tmp_path: Path,
) -> None:
    recorder = diagnostic.SensorCallbackRecorder(tmp_path, max_pending_callback_events=1)
    sensor = _FakeSensor()
    recorder.listen("rgb", sensor)
    sensor.emit(_sync_measurement(101, 5.05))
    sensor.emit(_sync_measurement(102, 5.10))

    assert recorder.queues["rgb"].qsize() == 1
    assert recorder.queue_high_water_marks["rgb"] == 1
    assert recorder.overflow_counts["rgb"] == 1
    raw_files = sorted((tmp_path / "callback_raw" / "rgb").glob("*.bgra"))
    assert len(raw_files) == 2
    assert [path.read_bytes() for path in raw_files] == [b"raw-101", b"raw-102"]

    pending: dict[str, dict[int, diagnostic.SensorMeasurementEvent]] = {
        "rgb": {},
        "flow": {},
    }
    with pytest.raises(diagnostic.DiagnosticError, match="overflow_counts"):
        recorder.finalize(pending)
    errors, interrupted = diagnostic._cleanup_owned_actors([sensor], [])
    assert errors == []
    assert not interrupted


def test_missing_rgb_frame_reports_last_frames_queues_and_sensor_liveness(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    sensors["flow"].emit(_sync_measurement(101, 5.05))

    with pytest.raises(diagnostic.DiagnosticError) as error:
        _resolve_test_capture(recorder, sensors, pending, world, target)

    message = str(error.value)
    assert '"rgb": [101]' in message
    assert '"latest_received"' in message
    assert '"queue_lengths"' in message
    assert '"sensor_alive"' in message
    assert '"elapsed_wait_seconds"' in message
    assert world.tick_calls > 0
    assert list((tmp_path / "callback_raw" / "flow").glob("*.f32"))


def test_neighboring_rgb_frame_is_not_substituted_for_expected_frame(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    sensors["rgb"].emit(_sync_measurement(102, 5.10))
    sensors["flow"].emit(_sync_measurement(101, 5.05))

    with pytest.raises(diagnostic.DiagnosticError) as error:
        _resolve_test_capture(recorder, sensors, pending, world, target)

    assert '"rgb": [101]' in str(error.value)
    assert '"rgb": [102]' in str(error.value)
    assert recorder.duplicate_frame_ids["rgb"] == set()


def test_delayed_optical_flow_callback_is_not_replaced_by_another_frame(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    sensors["rgb"].emit(_sync_measurement(101, 5.05))
    world.actions[102] = [(sensors["flow"], _sync_measurement(101, 5.05))]

    pairs = _resolve_test_capture(recorder, sensors, pending, world, target)

    assert pairs[101][1].frame_id == 101
    assert world.tick_calls == 1


def test_duplicate_callback_is_archived_and_rejected(tmp_path: Path) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    sensors["rgb"].emit(_sync_measurement(101, 5.05))
    sensors["rgb"].emit(_sync_measurement(101, 5.05))
    sensors["flow"].emit(_sync_measurement(101, 5.05))

    with pytest.raises(diagnostic.DiagnosticError, match="duplicate_expected_frame_ids"):
        _resolve_test_capture(recorder, sensors, pending, world, target)

    assert len(list((tmp_path / "callback_raw" / "rgb").glob("*.bgra"))) == 2
    assert recorder.duplicate_frame_ids["rgb"] == {101}


def test_out_of_order_callbacks_are_logged_but_paired_by_frame_id(
    tmp_path: Path,
) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    for sensor in sensors.values():
        sensor.emit(_sync_measurement(102, 5.10))
        sensor.emit(_sync_measurement(101, 5.05))
    contexts = [
        _scheduled_context(101, 5.05),
        _scheduled_context(102, 5.10),
    ]

    pairs = _resolve_test_capture(
        recorder,
        sensors,
        pending,
        world,
        target,
        contexts,
    )

    assert list(pairs) == [101, 102]
    assert len(recorder.out_of_order_callbacks) == 2
    assert all(pair[0].frame_id == frame for frame, pair in pairs.items())


def test_callback_after_timeout_is_still_archived_and_logged(tmp_path: Path) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)

    with pytest.raises(diagnostic.DiagnosticError):
        _resolve_test_capture(recorder, sensors, pending, world, target)

    sensors["rgb"].emit(_sync_measurement(101, 5.05))

    raw_files = list((tmp_path / "callback_raw" / "rgb").glob("*.bgra"))
    assert len(raw_files) == 1
    assert raw_files[0].read_bytes() == b"raw-101"
    records = [
        json.loads(line)
        for line in recorder.log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        item.get("event") == "sensor_callback"
        and item.get("frame_id") == 101
        for item in records
    )


def test_world_tick_advances_while_sensor_callbacks_are_pending(tmp_path: Path) -> None:
    recorder, sensors, pending, world, target = _sync_test_setup(tmp_path)
    world.actions[102] = [
        (sensors["rgb"], _sync_measurement(101, 5.05)),
        (sensors["flow"], _sync_measurement(101, 5.05)),
    ]

    pairs = _resolve_test_capture(recorder, sensors, pending, world, target)

    assert world.tick_calls == 1
    assert recorder.latest_world_frame == 102
    assert pairs[101][0].frame_id == pairs[101][1].frame_id == 101


def test_motion_schedule_preserves_physical_speed_across_timesteps() -> None:
    schedule_a = diagnostic.build_motion_schedule(0.05, 2.0, 0.2, 0.4)
    schedule_b = diagnostic.build_motion_schedule(0.1, 2.0, 0.2, 0.4)

    first_positive_a = next(offset for phase, offset in schedule_a if phase == "move_positive")
    first_positive_b = next(offset for phase, offset in schedule_b if phase == "move_positive")
    assert first_positive_a == pytest.approx(0.1)
    assert first_positive_b == pytest.approx(0.2)
    assert len(schedule_a) == 28
    assert len(schedule_b) == 14
    assert schedule_a[-1] == ("final_still", 0.0)
    assert schedule_b[-1] == ("final_still", 0.0)


def test_config_rejects_durations_that_do_not_fit_both_timesteps() -> None:
    with pytest.raises(ValueError, match="integer number"):
        diagnostic.validate_config(
            diagnostic.DiagnosticConfig(motion_duration_seconds=0.43)
        )


def test_sync_validation_checks_ids_and_timestamps() -> None:
    rgb = SimpleNamespace(frame=12, timestamp=0.6)
    flow = SimpleNamespace(frame=12, timestamp=0.6)

    assert diagnostic.validate_synchronized_pair(rgb, flow, 12, 0.6, 1e-5) == (
        12,
        0.6,
    )
    with pytest.raises(diagnostic.DiagnosticError, match="Frame mismatch"):
        diagnostic.validate_synchronized_pair(
            rgb,
            SimpleNamespace(frame=13, timestamp=0.6),
            12,
            0.6,
            1e-5,
        )
    with pytest.raises(diagnostic.DiagnosticError, match="timestamps"):
        diagnostic.validate_synchronized_pair(
            rgb,
            SimpleNamespace(frame=12, timestamp=0.7),
            12,
            0.6,
            1e-5,
        )


def test_flow_summary_uses_only_target_interior_pixels() -> None:
    flow = np.array([[[0.1, 0.2], [1.0, 1.0]]], dtype=np.float32)
    mask = np.array([[True, False]])

    summary = diagnostic._flow_summary(flow, mask)

    assert summary["valid"]
    assert summary["pixel_count"] == 1
    assert summary["median_raw_xy"] == pytest.approx([0.1, 0.2])
    assert summary["median_scaled_components_unassigned_units"] == pytest.approx(
        [0.2, 0.2]
    )


def test_interior_mask_erodes_target_boundary() -> None:
    polygon = np.array([[2, 2], [8, 2], [8, 8], [2, 8]], dtype=np.float64)

    mask = diagnostic.build_interior_mask(polygon, 12, 12, margin_pixels=1)

    assert mask[5, 5]
    assert not mask[2, 5]


def test_frame_manifest_records_both_sensor_transforms() -> None:
    matrix = np.eye(4)
    row = diagnostic._frame_manifest_row(
        7,
        0.35,
        "startup_still",
        {"location": {"x": 20.0}},
        {"location": {"x": 1.5}},
        {"location": {"x": 1.5}},
        matrix,
        matrix,
        matrix,
        "rgb_raw/frame.bgra",
        "rgb/frame.png",
        "optical_flow_raw/frame.f32",
        4,
        8,
    )

    assert row["camera_transforms"].keys() == {"rgb", "optical_flow"}
    assert row["camera_to_world_matrices"]["rgb"] == matrix.tolist()
    assert row["camera_to_world_matrices"]["optical_flow"] == matrix.tolist()


def test_cleanup_touches_only_owned_actors_and_stops_sensors() -> None:
    events: list[str] = []

    class Actor:
        def __init__(self, name: str) -> None:
            self.name = name

        def stop(self) -> None:
            events.append(f"stop:{self.name}")

        def destroy(self) -> bool:
            events.append(f"destroy:{self.name}")
            return True

    sensor = Actor("sensor")
    target = Actor("target")
    unrelated = Actor("unrelated")

    errors, interrupted = diagnostic._cleanup_owned_actors([sensor], [sensor, target])

    assert errors == []
    assert not interrupted
    assert events == ["stop:sensor", "destroy:target", "destroy:sensor"]
    assert unrelated.name not in " ".join(events)


def test_run_directory_refuses_to_overwrite_existing_files(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("unchanged", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        diagnostic._prepare_run_directory(output)

    assert (output / "keep.txt").read_text(encoding="utf-8") == "unchanged"


def test_offline_analysis_consumes_dual_camera_transform_manifest(
    tmp_path: Path,
) -> None:
    config = diagnostic.DiagnosticConfig(
        width=32,
        height=24,
        target_interior_margin_px=0,
        minimum_landmarks=1,
    )
    target_corners = np.array(
        [[0.0, -7.0, -5.0], [0.0, 7.0, -5.0], [0.0, 7.0, 5.0], [0.0, -7.0, 5.0]]
    )
    target_center = np.zeros(3)
    camera_matrix = np.eye(4)
    target_reference_matrix = np.eye(4)
    target_reference_matrix[0, 3] = 20.0
    reference_polygon, visible = diagnostic._project_world_polygon(
        target_corners,
        target_reference_matrix,
        camera_matrix,
        diagnostic.camera_intrinsics(32, 24, 90.0),
    )
    assert visible
    verified_mask = diagnostic.build_interior_mask(reference_polygon, 32, 24, 0)
    (tmp_path / "preflight").mkdir()
    np.save(tmp_path / "preflight" / "verified_visible_mask.npy", verified_mask)
    np.save(
        tmp_path / "preflight" / "verified_reference_polygon.npy",
        reference_polygon.astype(np.float32),
    )
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    zero_flow = np.zeros((24, 32, 2), dtype="<f4")
    rows = []

    for index in range(3):
        frame_id = index + 10
        image_relative = Path("rgb") / f"frame_{frame_id}.png"
        flow_relative = Path("optical_flow_raw") / f"frame_{frame_id}.f32"
        (tmp_path / "rgb").mkdir(exist_ok=True)
        (tmp_path / "optical_flow_raw").mkdir(exist_ok=True)
        assert cv2.imwrite(str(tmp_path / image_relative), image)
        (tmp_path / flow_relative).write_bytes(zero_flow.tobytes())
        target_matrix = np.eye(4)
        target_matrix[0, 3] = 20.0
        target_matrix[1, 3] = index * 0.1
        rows.append(
            {
                "frame_id": frame_id,
                "timestamp": index * 0.05,
                "phase": "startup_still" if index == 0 else "move_positive",
                "target_lateral_offset_command_m": index * 0.1,
                "target_to_world_matrix": target_matrix.tolist(),
                "camera_to_world_matrices": {
                    "rgb": camera_matrix.tolist(),
                    "optical_flow": camera_matrix.tolist(),
                },
                "target_plane_corners_local": target_corners.tolist(),
                "files": {
                    "rgb_png": str(image_relative),
                    "optical_flow_float32_raw": str(flow_relative),
                },
            }
        )

    analysis = diagnostic.analyze_configuration(
        tmp_path,
        rows,
        config,
        fixed_delta_seconds=0.05,
        target_center_local=target_center,
        preflight={
            "passed": True,
            "status": "VALID",
            "verified_visible_mask_file": "preflight/verified_visible_mask.npy",
            "verified_reference_polygon_file": "preflight/verified_reference_polygon.npy",
        },
    )

    assert analysis["frame_count"] == 3
    assert len(analysis["flow_frame_comparisons"]) == 3
    assert (tmp_path / "analysis" / "analysis.json").is_file()
    assert (tmp_path / "analysis" / "comparisons.csv").is_file()


def test_collect_failure_restores_original_settings_and_weather(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_settings = SimpleNamespace(
        synchronous_mode=False,
        fixed_delta_seconds=None,
        substepping=False,
        max_substep_delta_time=0.01,
        max_substeps=10,
    )
    original_weather = SimpleNamespace(cloudiness=12.0, wetness=3.0)

    class Blueprint:
        def set_attribute(self, _name: str, _value: str) -> None:
            return None

    class BlueprintLibrary:
        def filter(self, _blueprint_id: str) -> list[Blueprint]:
            return [Blueprint()]

        def find(self, _blueprint_id: str) -> Blueprint:
            return Blueprint()

    class World:
        def __init__(self) -> None:
            self.settings = copy.deepcopy(original_settings)
            self.applied_settings: list[SimpleNamespace] = []
            self.restored_weather: Any | None = None

        def get_map(self) -> SimpleNamespace:
            return SimpleNamespace(
                name="Town10HD_Opt",
                get_spawn_points=lambda: [object()],
            )

        def get_blueprint_library(self) -> BlueprintLibrary:
            return BlueprintLibrary()

        def get_settings(self) -> SimpleNamespace:
            return copy.deepcopy(self.settings)

        def apply_settings(self, settings: SimpleNamespace) -> None:
            self.settings = copy.deepcopy(settings)
            self.applied_settings.append(copy.deepcopy(settings))

        def get_weather(self) -> SimpleNamespace:
            return original_weather

        def set_weather(self, weather: Any) -> None:
            self.restored_weather = weather

        def try_spawn_actor(self, _blueprint: Blueprint, _spawn_point: object) -> None:
            return None

    world = World()

    class Client:
        def __init__(self, _host: str, _port: int) -> None:
            return None

        def set_timeout(self, _timeout: float) -> None:
            return None

        def get_client_version(self) -> str:
            return "0.9.16"

        def get_server_version(self) -> str:
            return "0.9.16"

        def get_world(self) -> World:
            return world

    carla_module = ModuleType("carla")
    carla_module.Client = Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "carla", carla_module)

    report = diagnostic.collect_diagnostic(
        diagnostic.DiagnosticConfig(output_dir=tmp_path / "mocked-run")
    )

    assert report["status"] == "FAILED"
    assert "Could not spawn the diagnostic camera rig" in report["errors"][0]
    assert world.settings.synchronous_mode is original_settings.synchronous_mode
    assert world.settings.fixed_delta_seconds is original_settings.fixed_delta_seconds
    assert world.applied_settings[-1].synchronous_mode is False
    assert world.restored_weather is original_weather
