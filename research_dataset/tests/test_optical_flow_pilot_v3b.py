"""Offline tests for Pilot v3B helpers; no CARLA server is required."""

from __future__ import annotations

import json
import queue
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Mapping
from unittest.mock import patch

import numpy as np

import research_dataset.tools.optical_flow_pilot_v3b as pilot_v3b
from research_dataset.tools.optical_flow_geometry_v3 import decode_carla_depth_bgra
from research_dataset.tools.optical_flow_pilot_v3b import (
    ExperimentConfig,
    FrameSynchronizationError,
    _cleanup_experiment_resources,
    _drain_sensor_queues,
    _initial_run_report,
    _lag_failure_diagnostics,
    _listen_to_sensor,
    _persist_final_outputs,
    _sensor_queue_callback,
    _validate_complete_frame_sequence,
    SensorCallbackDiagnostics,
    SensorFrameTrace,
    build_frame_metadata,
    calculate_flow_metrics,
    decode_optical_flow,
    validate_config,
    validate_synchronized_measurements,
)


class OpticalFlowDecodingTests(unittest.TestCase):
    def test_decodes_raw_little_endian_float32_pairs(self) -> None:
        expected = np.array(
            [[[1.25, -2.0], [0.5, 0.0]], [[-0.25, 1.0], [2.0, -1.5]]],
            dtype="<f4",
        )
        decoded = decode_optical_flow(expected.tobytes(), width=2, height=2)
        self.assertEqual(decoded.dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(decoded, expected)

    def test_decodes_little_endian_xy_components_in_pixel_order(self) -> None:
        raw = bytes.fromhex("0000803f000040bf")
        decoded = decode_optical_flow(raw, width=1, height=1)
        np.testing.assert_array_equal(decoded, np.array([[[1.0, -0.75]]], dtype=np.float32))

    def test_rejects_bad_size_non_finite_and_out_of_range_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 16"):
            decode_optical_flow(b"\x00" * 15, width=2, height=1)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            decode_optical_flow(
                np.array([[[np.nan, 0.0]]], dtype="<f4").tobytes(),
                width=1,
                height=1,
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            decode_optical_flow(
                np.array([[[2.1, 0.0]]], dtype="<f4").tobytes(),
                width=1,
                height=1,
            )


class DepthDecodingTests(unittest.TestCase):
    def test_decodes_bgra_bytes_with_carla_rgb_significance_and_metric_scale(self) -> None:
        # CARLA stores R as the least-significant depth byte; raw_data is BGRA.
        raw = bytes((0, 0, 0, 255, 3, 2, 1, 17, 255, 255, 255, 0))
        decoded = decode_carla_depth_bgra(raw, width=3, height=1)
        self.assertEqual(decoded[0, 0], 0.0)
        self.assertAlmostEqual(
            decoded[0, 1],
            (1 + 2 * 256 + 3 * 256**2) * 1000.0 / (256**3 - 1),
        )
        self.assertAlmostEqual(decoded[0, 2], 1000.0)


class FlowMetricTests(unittest.TestCase):
    def test_calculates_components_magnitude_and_threshold_percentages(self) -> None:
        flow = np.array(
            [[[3.0, 4.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 2.0]]],
            dtype=np.float32,
        )
        # Metric helper accepts synthetic values; documented range validation
        # is performed on raw sensor data by decode_optical_flow().
        metrics = calculate_flow_metrics(flow, thresholds=(0.0, 2.0))
        self.assertAlmostEqual(metrics["mean_horizontal_flow"], 1.0)
        self.assertAlmostEqual(metrics["mean_vertical_flow"], 1.5)
        self.assertAlmostEqual(metrics["mean_flow_magnitude"], 2.0)
        self.assertAlmostEqual(metrics["median_flow_magnitude"], 1.5)
        self.assertAlmostEqual(metrics["maximum_flow_magnitude"], 5.0)
        self.assertAlmostEqual(
            metrics["percentage_pixels_above_magnitude_threshold"]["2"],
            25.0,
        )

    def test_rejects_malformed_flow_and_thresholds(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            calculate_flow_metrics(np.zeros((2, 2)), thresholds=(0.1,))
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_flow_metrics(
                np.array([[[np.inf, 0.0]]]),
                thresholds=(0.1,),
            )
        with self.assertRaisesRegex(ValueError, "thresholds"):
            calculate_flow_metrics(np.zeros((1, 1, 2)), thresholds=(-1.0,))


class SynchronizationTests(unittest.TestCase):
    @staticmethod
    def _measurement(frame: int, timestamp: float) -> SimpleNamespace:
        return SimpleNamespace(frame=frame, timestamp=timestamp)

    def test_accepts_matching_ids_and_timestamps(self) -> None:
        frame_id, timestamp = validate_synchronized_measurements(
            self._measurement(42, 2.1),
            self._measurement(42, 2.1 + 1e-8),
            self._measurement(42, 2.1 - 1e-8),
        )
        self.assertEqual(frame_id, 42)
        self.assertAlmostEqual(timestamp, 2.1)

    def test_rejects_frame_timestamp_and_malformed_mismatches(self) -> None:
        with self.assertRaisesRegex(FrameSynchronizationError, "frame IDs"):
            validate_synchronized_measurements(
                self._measurement(1, 0.0),
                self._measurement(2, 0.0),
                self._measurement(1, 0.0),
            )
        with self.assertRaisesRegex(FrameSynchronizationError, "timestamps differ"):
            validate_synchronized_measurements(
                self._measurement(1, 0.0),
                self._measurement(1, 0.0),
                self._measurement(1, 0.01),
            )
        with self.assertRaisesRegex(FrameSynchronizationError, "valid frame"):
            validate_synchronized_measurements(
                SimpleNamespace(frame="bad", timestamp=0.0),
                self._measurement(1, 0.0),
                self._measurement(1, 0.0),
            )
        with self.assertRaisesRegex(FrameSynchronizationError, "valid frame"):
            validate_synchronized_measurements(
                SimpleNamespace(frame=1.5, timestamp=0.0),
                self._measurement(1, 0.0),
                self._measurement(1, 0.0),
            )

    def test_queue_drain_retains_every_measurement_in_capture_interval(self) -> None:
        sensor_queue: queue.Queue[SimpleNamespace] = queue.Queue()
        sensor_queue.put(self._measurement(10, 0.5))
        sensor_queue.put(self._measurement(11, 0.55))
        maps: dict[str, dict[int, SimpleNamespace]] = {"rgb": {}}
        _drain_sensor_queues({"rgb": sensor_queue}, maps, 10, 11)
        self.assertEqual(set(maps["rgb"]), {10, 11})
        self.assertTrue(sensor_queue.empty())

    def test_queue_drain_rejects_out_of_range_and_duplicate_frames(self) -> None:
        for frame in (9, 12):
            with self.subTest(frame=frame):
                sensor_queue: queue.Queue[SimpleNamespace] = queue.Queue()
                sensor_queue.put(self._measurement(frame, 0.5))
                trace = SensorFrameTrace()
                with self.assertRaisesRegex(FrameSynchronizationError, "Unexpected"):
                    _drain_sensor_queues(
                        {"rgb": sensor_queue},
                        {"rgb": {}},
                        10,
                        11,
                        trace,
                        10,
                    )

        sensor_queue = queue.Queue()
        sensor_queue.put(self._measurement(10, 0.5))
        maps = {"rgb": {10: self._measurement(10, 0.5)}}
        trace = SensorFrameTrace()
        with self.assertRaisesRegex(FrameSynchronizationError, "Duplicate"):
            _drain_sensor_queues({"rgb": sensor_queue}, maps, 10, 11, trace, 10)

    def test_callback_diagnostics_count_and_bound_recent_frame_history(self) -> None:
        diagnostics = SensorCallbackDiagnostics(("rgb",), history_limit=2)
        sensor_queue: queue.Queue[SimpleNamespace] = queue.Queue()
        callback = _sensor_queue_callback("rgb", sensor_queue, diagnostics)
        measurements = [
            self._measurement(frame, frame / 20.0)
            for frame in (10, 11, 12)
        ]

        for measurement in measurements:
            callback(measurement)

        snapshot = diagnostics.snapshot()
        self.assertEqual(snapshot["rgb"]["callback_count"], 3)
        self.assertEqual(
            snapshot["rgb"]["recent_measurement_frame_ids"],
            [11, 12],
        )
        self.assertEqual(sensor_queue.qsize(), 3)
        self.assertIs(sensor_queue.get_nowait(), measurements[0])

    def test_sensor_frame_trace_records_callback_and_queue_order(self) -> None:
        trace = SensorFrameTrace(event_limit=16)
        trace.configure(10)
        sensor_queue: queue.Queue[SimpleNamespace] = queue.Queue()
        diagnostics = SensorCallbackDiagnostics(("rgb",))
        measurement = self._measurement(10, 0.5)

        _sensor_queue_callback("rgb", sensor_queue, diagnostics, trace)(measurement)
        measurement_maps: dict[str, dict[int, SimpleNamespace]] = {"rgb": {}}
        _drain_sensor_queues(
            {"rgb": sensor_queue},
            measurement_maps,
            10,
            11,
            trace,
            10,
        )

        events = trace.snapshot()["events"]
        self.assertEqual(
            [event["event"] for event in events],
            [
                "callback_entry",
                "before_queue_put",
                "after_queue_put",
                "queue_get_attempt",
                "after_queue_get",
                "after_frame_map_insert",
                "queue_get_attempt",
            ],
        )
        self.assertTrue(
            all(
                event["sensor"] == "rgb"
                and event["frame_id"]
                == (None if event["event"] == "queue_get_attempt" else 10)
                for event in events
            )
        )
        timestamps = [event["monotonic_timestamp"] for event in events]
        self.assertEqual(timestamps, sorted(timestamps))

    def test_queue_drain_traces_get_attempt_without_peeking(self) -> None:
        measurement = self._measurement(10, 0.5)

        class GetOnlyQueue:
            def __init__(self) -> None:
                self.measurements = [measurement]
                self.get_calls = 0

            @property
            def mutex(self) -> Any:
                raise AssertionError("queue drain must not peek at the queue")

            @property
            def queue(self) -> Any:
                raise AssertionError("queue drain must not peek at the queue")

            def get_nowait(self) -> SimpleNamespace:
                self.get_calls += 1
                if not self.measurements:
                    raise queue.Empty
                return self.measurements.pop(0)

        sensor_queue: Any = GetOnlyQueue()
        trace = SensorFrameTrace(event_limit=8)
        trace.configure(10)
        measurement_maps: dict[str, dict[int, SimpleNamespace]] = {"rgb": {}}
        _drain_sensor_queues(
            {"rgb": sensor_queue},
            measurement_maps,
            10,
            11,
            trace,
            10,
        )

        events = trace.snapshot()["events"]
        self.assertEqual(sensor_queue.get_calls, 2)
        self.assertEqual(
            [(event["event"], event["frame_id"]) for event in events],
            [
                ("queue_get_attempt", None),
                ("after_queue_get", 10),
                ("after_frame_map_insert", 10),
                ("queue_get_attempt", None),
            ],
        )
        self.assertEqual(set(measurement_maps["rgb"]), {10})

    def test_sensor_frame_trace_is_rolling_and_retains_failure_context(self) -> None:
        trace = SensorFrameTrace(event_limit=5)
        trace.configure(10)
        trace.record("rgb", 1, "old_event", simulation_timestamp=0.05)
        trace.record("rgb", 10, "callback_entry", simulation_timestamp=0.5)
        trace.record("rgb", 12, "callback_entry", simulation_timestamp=0.6)
        trace.record("world", 20, "world_tick")
        trace.record(
            "world",
            20,
            "world_snapshot",
            simulation_timestamp=1.0,
            tick_frame_id=20,
        )
        trace.record(
            "world",
            11,
            "missing_frame_lag",
            tick_frame_id=20,
        )

        # The report takes this snapshot after failure; the bounded tail still
        # contains events on both sides of the missing frame and its marker.
        snapshot = trace.snapshot()
        self.assertEqual(snapshot["first_frame_id"], 10)
        self.assertEqual(snapshot["last_frame_id"], 20)
        self.assertEqual(snapshot["event_count"], 6)
        self.assertEqual(snapshot["dropped_event_count"], 1)
        self.assertEqual(len(snapshot["events"]), 5)
        self.assertEqual(
            [event["event"] for event in snapshot["events"]],
            [
                "callback_entry",
                "callback_entry",
                "world_tick",
                "world_snapshot",
                "missing_frame_lag",
            ],
        )
        self.assertEqual(snapshot["events"][0]["frame_id"], 10)
        self.assertEqual(snapshot["events"][0]["simulation_timestamp"], 0.5)
        self.assertEqual(snapshot["events"][-1]["frame_id"], 11)
        self.assertEqual(snapshot["events"][-1]["tick_frame_id"], 20)

    def test_tick_snapshot_trace_keeps_frame_timestamp_and_observation_fields(self) -> None:
        trace = SensorFrameTrace()
        trace.record("world", 52, "world_tick")
        trace.record(
            "world",
            52,
            "world_snapshot",
            simulation_timestamp=2.6,
            tick_frame_id=52,
        )

        tick_event, snapshot_event = trace.snapshot()["events"]
        self.assertEqual(tick_event["frame_id"], 52)
        self.assertIsNone(tick_event["simulation_timestamp"])
        self.assertEqual(snapshot_event["frame_id"], 52)
        self.assertEqual(snapshot_event["tick_frame_id"], 52)
        self.assertEqual(snapshot_event["simulation_timestamp"], 2.6)
        self.assertIsInstance(snapshot_event["monotonic_timestamp"], float)

    def test_listener_outcomes_record_return_and_exception_without_hiding_error(self) -> None:
        class FakeSensor:
            def __init__(self, error: Exception | None = None) -> None:
                self.error = error

            def listen(self, _callback: Any) -> None:
                if self.error is not None:
                    raise self.error

        trace = SensorFrameTrace()
        outcomes: dict[str, dict[str, Any]] = {}
        _listen_to_sensor(
            "rgb",
            FakeSensor(),
            lambda _measurement: None,
            outcomes,
            trace,
        )
        self.assertTrue(outcomes["rgb"]["invoked"])
        self.assertTrue(outcomes["rgb"]["returned_without_exception"])
        self.assertIsNone(outcomes["rgb"]["raised_exception"])
        self.assertEqual(trace.snapshot()["events"][-1]["event"], "listen_returned")

        failing_sensor = FakeSensor(RuntimeError("listen failed"))
        with self.assertRaisesRegex(RuntimeError, "listen failed"):
            _listen_to_sensor(
                "depth",
                failing_sensor,
                lambda _measurement: None,
                outcomes,
                trace,
            )
        self.assertFalse(outcomes["depth"]["returned_without_exception"])
        self.assertEqual(
            outcomes["depth"]["raised_exception"],
            {"type": "RuntimeError", "message": "listen failed"},
        )
        self.assertEqual(trace.snapshot()["events"][-1]["event"], "listen_raised")

    def test_callback_trace_preserves_measurement_and_queue_acceptance(self) -> None:
        measurement = self._measurement(10, 0.5)
        sensor_queue: queue.Queue[SimpleNamespace] = queue.Queue()
        diagnostics = SensorCallbackDiagnostics(("rgb",))
        trace = SensorFrameTrace()
        trace.configure(10)
        callback = _sensor_queue_callback("rgb", sensor_queue, diagnostics, trace)

        callback(measurement)
        maps: dict[str, dict[int, SimpleNamespace]] = {"rgb": {}}
        _drain_sensor_queues(
            {"rgb": sensor_queue},
            maps,
            10,
            11,
            trace,
            10,
        )

        self.assertTrue(sensor_queue.empty())
        self.assertIs(maps["rgb"][10], measurement)
        callback_events = trace.snapshot()["events"]
        for event_name in ("callback_entry", "after_queue_put"):
            event = next(
                event
                for event in callback_events
                if event["event"] == event_name
            )
            self.assertEqual(event["frame_id"], 10)
            self.assertEqual(event["simulation_timestamp"], 0.5)

    def test_lag_failure_diagnostics_report_queue_and_map_ids_without_consuming(self) -> None:
        queues: dict[str, queue.Queue[SimpleNamespace]] = {
            "rgb": queue.Queue(),
            "depth": queue.Queue(),
            "optical_flow": queue.Queue(),
        }
        queues["rgb"].put(self._measurement(102, 5.1))
        queues["rgb"].put(self._measurement(103, 5.15))
        measurement_maps = {
            "rgb": {101: self._measurement(101, 5.05)},
            "depth": {},
            "optical_flow": {101: self._measurement(101, 5.05)},
        }

        diagnostics = _lag_failure_diagnostics(
            tick_frame=110,
            expected_frame=102,
            lag=8,
            missing_sensors=("depth", "optical_flow"),
            queues=queues,
            measurement_maps=measurement_maps,
        )

        self.assertEqual(diagnostics["world_tick_frame_id"], 110)
        self.assertEqual(diagnostics["expected_frame_id"], 102)
        self.assertEqual(diagnostics["lag_frames"], 8)
        self.assertEqual(
            diagnostics["missing_sensors"],
            ["depth", "optical_flow"],
        )
        self.assertEqual(
            diagnostics["queued_frame_ids"]["rgb"]["frame_ids"],
            [102, 103],
        )
        self.assertEqual(
            diagnostics["stored_frame_map_ids"]["rgb"]["frame_ids"],
            [101],
        )
        self.assertEqual(queues["rgb"].qsize(), 2)


class MetadataAndConfigurationTests(unittest.TestCase):
    def test_builds_json_serializable_frame_metadata(self) -> None:
        metadata = build_frame_metadata(
            frame_id=99,
            timestamp=4.95,
            files={
                "rgb": "rgb/frame_00000099.png",
                "depth_raw_bgra_npy": "depth/frame_00000099.npy",
                "optical_flow_raw_float32_npy": "optical_flow/frame_00000099.npy",
            },
            vehicle_transform={"location": {"x": 1.0, "y": 2.0, "z": 3.0}},
            camera_transform={"location": {"x": 2.5, "y": 2.0, "z": 4.4}},
            vehicle_speed_mps=0.0,
        )
        decoded = json.loads(json.dumps(metadata, allow_nan=False))
        self.assertEqual(decoded["frame_id"], 99)
        self.assertEqual(decoded["files"]["rgb"], "rgb/frame_00000099.png")

    def test_accepts_default_configuration(self) -> None:
        validate_config(ExperimentConfig(output_dir=Path("pilot-test-output")))

    def test_rejects_invalid_configuration_values(self) -> None:
        invalid = (
            ExperimentConfig(port=0),
            ExperimentConfig(frame_count=99),
            ExperimentConfig(stationary_consecutive_frames=0),
            ExperimentConfig(sensor_timeout_seconds=0.0),
            ExperimentConfig(flow_thresholds=(-0.1,)),
        )
        for config in invalid:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_run_starts_fail_closed_and_requires_exact_contiguous_frames(self) -> None:
        report = _initial_run_report(frame_count=3)
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(report["execution_state"], "RUNNING")
        _validate_complete_frame_sequence([40, 41, 42], expected_count=3)
        with self.assertRaisesRegex(RuntimeError, "expected exactly 3"):
            _validate_complete_frame_sequence([40, 41], expected_count=3)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            _validate_complete_frame_sequence([40, 42, 43], expected_count=3)

    def test_server_version_timeout_is_recorded_with_failing_carla_stage(self) -> None:
        timeout_message = (
            "time-out of 10000ms while waiting for the simulator, "
            "make sure the simulator is ready and connected to 127.0.0.1:2000"
        )

        class FakeClient:
            def __init__(self, _host: str, _port: int) -> None:
                pass

            def set_timeout(self, _seconds: float) -> None:
                pass

            def get_client_version(self) -> str:
                return "0.9.16"

            def get_server_version(self) -> str:
                raise RuntimeError(timeout_message)

        fake_carla = ModuleType("carla")
        fake_carla.Client = FakeClient
        trace_payload = {
            "first_frame_id": 80533,
            "last_frame_id": 80537,
            "event_limit": 128,
            "event_count": 1,
            "dropped_event_count": 0,
            "events": [
                {
                    "sensor": "rgb",
                    "frame_id": 80533,
                    "event": "callback_entry",
                    "monotonic_timestamp": 1.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "pilot-output"
            with patch.dict("sys.modules", {"carla": fake_carla}):
                with patch.object(
                    SensorFrameTrace,
                    "snapshot",
                    return_value=trace_payload,
                ):
                    report = pilot_v3b.collect_experiment(
                        ExperimentConfig(output_dir=output_dir)
                    )

            persisted = json.loads(
                (output_dir / "reports" / "experiment_report.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(report["status"], "FAILED")
        self.assertEqual(report["errors"], [f"RuntimeError: {timeout_message}"])
        self.assertEqual(
            persisted["failure_diagnostics"]["current_carla_call"],
            "client.get_server_version",
        )
        self.assertEqual(
            persisted["failure_diagnostics"]["exception"],
            f"RuntimeError: {timeout_message}",
        )
        self.assertEqual(persisted["callback_diagnostics"]["by_sensor"]["rgb"]["callback_count"], 0)
        self.assertEqual(
            persisted["callback_diagnostics"]["listener_outcomes"],
            {},
        )
        self.assertIn(
            "does not verify server publication",
            persisted["callback_diagnostics"]["listener_outcomes_note"],
        )
        self.assertEqual(persisted["sensor_frame_trace"], trace_payload)

    def test_final_report_write_failure_cannot_leave_success_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            metadata_dir = root / "metadata"
            reports_dir = root / "reports"
            metadata_dir.mkdir()
            reports_dir.mkdir()
            report_path = reports_dir / "experiment_report.json"
            pilot_v3b._atomic_json(report_path, _initial_run_report(frame_count=100))
            report = _initial_run_report(frame_count=100)
            report.update(status="COMPLETE", execution_state="FINISHED")
            real_atomic_json = pilot_v3b._atomic_json

            def fail_final_report(path: Path, payload: Mapping[str, Any]) -> None:
                if path == report_path:
                    raise OSError("simulated disk-full condition")
                real_atomic_json(path, payload)

            with patch(
                "research_dataset.tools.optical_flow_pilot_v3b._atomic_json",
                side_effect=fail_final_report,
            ):
                _persist_final_outputs(
                    {"metadata": metadata_dir, "reports": reports_dir},
                    report,
                    [],
                    [],
                    (),
                )

            self.assertEqual(report["status"], "FAILED")
            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["status"], "INCOMPLETE")

    def test_cleanup_continues_after_keyboard_interrupt_and_restores_world(self) -> None:
        calls: list[str] = []

        class Sensor:
            id = 7

            def stop(self) -> None:
                calls.append("stop")
                raise KeyboardInterrupt

            def destroy(self) -> bool:
                calls.append("destroy")
                return True

        class World:
            def apply_settings(self, _settings: object) -> None:
                del _settings
                calls.append("settings")

            def set_weather(self, _weather: object) -> None:
                del _weather
                calls.append("weather")

        sensor = Sensor()
        errors, interrupted = _cleanup_experiment_resources(
            World(),
            object(),
            object(),
            {"rgb": sensor},
            [sensor],
        )
        self.assertTrue(interrupted)
        self.assertEqual(calls, ["stop", "destroy", "settings", "weather"])
        self.assertEqual(len(errors), 1)
        self.assertIn("KeyboardInterrupt", errors[0])

    def test_cleanup_marks_destroy_failure_but_still_restores_world(self) -> None:
        calls: list[str] = []

        class Actor:
            id = 8

            def destroy(self) -> bool:
                calls.append("destroy")
                return False

        class World:
            def apply_settings(self, _settings: object) -> None:
                del _settings
                calls.append("settings")

            def set_weather(self, _weather: object) -> None:
                del _weather
                calls.append("weather")

        errors, interrupted = _cleanup_experiment_resources(
            World(),
            object(),
            object(),
            {},
            [Actor()],
        )
        self.assertFalse(interrupted)
        self.assertEqual(calls, ["destroy", "settings", "weather"])
        self.assertIn("destruction failure", errors[0])

    def test_settings_restore_failure_does_not_skip_weather_restore(self) -> None:
        calls: list[str] = []

        class World:
            def apply_settings(self, _settings: object) -> None:
                del _settings
                calls.append("settings")
                raise RuntimeError("settings restore unavailable")

            def set_weather(self, _weather: object) -> None:
                del _weather
                calls.append("weather")

        errors, interrupted = _cleanup_experiment_resources(
            World(),
            object(),
            object(),
            {},
            [],
        )
        self.assertFalse(interrupted)
        self.assertEqual(calls, ["settings", "weather"])
        self.assertEqual(len(errors), 1)
        self.assertIn("World settings restore failed", errors[0])


if __name__ == "__main__":
    unittest.main()
