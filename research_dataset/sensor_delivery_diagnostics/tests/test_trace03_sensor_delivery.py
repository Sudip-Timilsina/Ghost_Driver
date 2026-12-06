"""Offline tests for the standalone TRACE03 diagnostic."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from research_dataset.sensor_delivery_diagnostics import trace03_sensor_delivery as trace03


class CallbackRecordingTests(unittest.TestCase):
    def test_records_raw_frame_ids_timestamps_and_multiple_sensors(self) -> None:
        recorder = trace03.CallbackEventRecorder()
        rgb_callback = recorder.callback("rgb")
        depth_callback = recorder.callback("depth")

        rgb_measurement = SimpleNamespace(frame=42, timestamp=2.1)
        depth_measurement = SimpleNamespace(frame=43, timestamp=2.15)
        rgb_callback(rgb_measurement)
        depth_callback(depth_measurement)

        events = recorder.snapshot()
        self.assertEqual(
            [(event["sensor_name"], event["frame_id"]) for event in events],
            [("rgb", 42), ("depth", 43)],
        )
        self.assertEqual(
            [event["simulation_timestamp"] for event in events],
            [2.1, 2.15],
        )
        self.assertTrue(
            all(isinstance(event["monotonic_arrival_time"], float) for event in events)
        )

    def test_stores_all_callback_entries_without_a_capacity_limit(self) -> None:
        recorder = trace03.CallbackEventRecorder()
        callback = recorder.callback("rgb")
        for frame_id in range(1500):
            callback(SimpleNamespace(frame=frame_id, timestamp=frame_id * 0.05))

        events = recorder.snapshot()
        self.assertEqual(len(events), 1500)
        self.assertEqual(events[0]["frame_id"], 0)
        self.assertEqual(events[-1]["frame_id"], 1499)


class DeliveryAnalysisTests(unittest.TestCase):
    def test_reports_missing_duplicate_out_of_order_ids_and_arrival_delays(self) -> None:
        world_timeline = [
            {
                "tick_frame_id": frame_id,
                "tick_call_started_monotonic": float(frame_id),
                "tick_return_monotonic": float(frame_id) + 0.01,
                "snapshot_observed_monotonic": float(frame_id) + 0.02,
            }
            for frame_id in (100, 101, 102, 103)
        ]
        callback_timeline = [
            {
                "sensor_name": "rgb",
                "frame_id": 100,
                "simulation_timestamp": 5.0,
                "monotonic_arrival_time": 100.03,
            },
            {
                "sensor_name": "rgb",
                "frame_id": 102,
                "simulation_timestamp": 5.1,
                "monotonic_arrival_time": 102.03,
            },
            {
                "sensor_name": "rgb",
                "frame_id": 102,
                "simulation_timestamp": 5.1,
                "monotonic_arrival_time": 102.04,
            },
            {
                "sensor_name": "rgb",
                "frame_id": 101,
                "simulation_timestamp": 5.05,
                "monotonic_arrival_time": 103.03,
            },
            {
                "sensor_name": "depth",
                "frame_id": 100,
                "simulation_timestamp": 5.0,
                "monotonic_arrival_time": 100.04,
            },
        ]

        analysis = trace03.analyze_sensor_delivery(
            world_timeline,
            callback_timeline,
        )

        rgb = analysis["rgb"]
        self.assertEqual(rgb["missing_frame_ids"], [103])
        self.assertEqual(rgb["duplicate_frame_ids"], [102])
        self.assertEqual(rgb["out_of_order_frame_ids"], [101])
        self.assertEqual(
            rgb["observed_callback_frame_ids"],
            [100, 102, 102, 101],
        )
        self.assertAlmostEqual(
            rgb["callback_arrival_delays"][0]["seconds_from_tick_return"],
            0.02,
        )
        self.assertEqual(
            analysis["depth"]["missing_frame_ids"],
            [101, 102, 103],
        )
        self.assertEqual(
            analysis["optical_flow"]["missing_frame_ids"],
            [100, 101, 102, 103],
        )


class ListenerAndDrainTests(unittest.TestCase):
    def test_records_listener_success_and_exception_separately(self) -> None:
        class FakeSensor:
            def __init__(self, error: Exception | None = None) -> None:
                self.error = error

            def listen(self, _callback: Any) -> None:
                if self.error is not None:
                    raise self.error

        success = trace03.register_sensor_listener(
            "rgb",
            FakeSensor(),
            lambda _measurement: None,
        )
        failure = trace03.register_sensor_listener(
            "depth",
            FakeSensor(RuntimeError("listener failed")),
            lambda _measurement: None,
        )

        self.assertTrue(success["invoked"])
        self.assertTrue(success["returned_successfully"])
        self.assertIsNone(success["raised_exception"])
        self.assertFalse(failure["returned_successfully"])
        self.assertEqual(
            failure["raised_exception"]["type"],
            "RuntimeError",
        )
        self.assertEqual(
            failure["raised_exception"]["message"],
            "listener failed",
        )

    def test_callback_arriving_during_drain_is_retained(self) -> None:
        class FakeClock:
            def __init__(self) -> None:
                self.current = 1.0
                self.recorder = trace03.CallbackEventRecorder()

            def monotonic(self) -> float:
                return self.current

            def sleep(self, duration: float) -> None:
                self.recorder.callback("optical_flow")(
                    SimpleNamespace(frame=7, timestamp=0.35)
                )
                self.current += duration

        clock = FakeClock()
        timing = trace03.wait_for_callback_drain(
            0.25,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertAlmostEqual(timing["duration_seconds"], 0.25)
        self.assertEqual(clock.recorder.snapshot()[0]["frame_id"], 7)


class DiagnosticRunTests(unittest.TestCase):
    class FakeActor:
        def __init__(self, world: Any, name: str, is_sensor: bool = False) -> None:
            self.world = world
            self.name = name
            self.is_sensor = is_sensor
            self.callback: Any = None
            self.stopped = False
            self.destroyed = False

        def listen(self, callback: Any) -> None:
            self.world.order.append(f"listen:{self.name}")
            self.callback = callback

        def stop(self) -> None:
            self.stopped = True

        def destroy(self) -> bool:
            self.destroyed = True
            return True

    class FakeBlueprint:
        def __init__(self, blueprint_id: str) -> None:
            self.id = blueprint_id
            self.attributes: dict[str, str] = {}

        def set_attribute(self, name: str, value: str) -> None:
            self.attributes[name] = value

    class FakeBlueprintLibrary:
        def find(self, blueprint_id: str) -> "DiagnosticRunTests.FakeBlueprint":
            return DiagnosticRunTests.FakeBlueprint(blueprint_id)

    class FakeWorldMap:
        name = "Town10HD_Opt"

        @staticmethod
        def get_spawn_points() -> list[str]:
            return ["spawn"]

    class FakeWorld:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(
                synchronous_mode=False,
                fixed_delta_seconds=None,
            )
            self.frame = 0
            self.order: list[str] = []
            self.sensors: list[DiagnosticRunTests.FakeActor] = []
            self.vehicle: DiagnosticRunTests.FakeActor | None = None
            self.sensor_attributes: dict[str, dict[str, str]] = {}
            self.sensor_transforms: dict[str, Any] = {}

        def get_map(self) -> "DiagnosticRunTests.FakeWorldMap":
            return DiagnosticRunTests.FakeWorldMap()

        def get_settings(self) -> Any:
            return SimpleNamespace(
                synchronous_mode=self.settings.synchronous_mode,
                fixed_delta_seconds=self.settings.fixed_delta_seconds,
            )

        def apply_settings(self, settings: Any) -> None:
            self.settings = SimpleNamespace(
                synchronous_mode=settings.synchronous_mode,
                fixed_delta_seconds=settings.fixed_delta_seconds,
            )

        @staticmethod
        def get_blueprint_library() -> "DiagnosticRunTests.FakeBlueprintLibrary":
            return DiagnosticRunTests.FakeBlueprintLibrary()

        def try_spawn_actor(self, _blueprint: Any, _spawn_point: Any) -> Any:
            self.vehicle = DiagnosticRunTests.FakeActor(self, "vehicle")
            return self.vehicle

        def spawn_actor(
            self,
            blueprint: Any,
            _transform: Any,
            attach_to: Any,
            attachment_type: Any,
        ) -> Any:
            self.assert_sensor_attachment(attach_to, attachment_type)
            sensor = DiagnosticRunTests.FakeActor(
                self,
                blueprint.id,
                is_sensor=True,
            )
            self.sensor_attributes[blueprint.id] = dict(blueprint.attributes)
            self.sensor_transforms[blueprint.id] = _transform
            self.sensors.append(sensor)
            return sensor

        @staticmethod
        def assert_sensor_attachment(attach_to: Any, attachment_type: Any) -> None:
            if attach_to is None or attachment_type != "rigid":
                raise AssertionError("Sensor must be rigidly attached to vehicle")

        def tick(self, _timeout: float) -> int:
            self.order.append("tick")
            if len([item for item in self.order if item.startswith("listen:")]) != 3:
                raise AssertionError("All listeners must precede the first tick")
            self.frame += 1
            for sensor in self.sensors:
                if sensor.callback is not None:
                    sensor.callback(
                        SimpleNamespace(
                            frame=self.frame,
                            timestamp=self.frame * trace03.FIXED_DELTA_SECONDS,
                        )
                    )
            return self.frame

        def get_snapshot(self) -> Any:
            return SimpleNamespace(
                frame=self.frame,
                timestamp=SimpleNamespace(
                    elapsed_seconds=self.frame * trace03.FIXED_DELTA_SECONDS
                ),
            )

    class FakeClient:
        def __init__(self, world: Any, host: str, port: int) -> None:
            self.world = world
            self.host = host
            self.port = port
            self.timeout: float | None = None

        def set_timeout(self, timeout: float) -> None:
            self.timeout = timeout

        @staticmethod
        def get_client_version() -> str:
            return trace03.REQUIRED_CARLA_VERSION

        @staticmethod
        def get_server_version() -> str:
            return trace03.REQUIRED_CARLA_VERSION

        def get_world(self) -> Any:
            return self.world

    class FakeCarla:
        class AttachmentType:
            Rigid = "rigid"

        Location = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))
        Rotation = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))
        Transform = staticmethod(
            lambda location, rotation: SimpleNamespace(
                location=location,
                rotation=rotation,
            )
        )

        def __init__(self, world: Any) -> None:
            self.world = world
            self.client: DiagnosticRunTests.FakeClient | None = None

        def Client(self, host: str, port: int) -> Any:
            self.client = DiagnosticRunTests.FakeClient(self.world, host, port)
            return self.client

    def test_run_registers_before_ticks_drains_and_restores_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            world = self.FakeWorld()
            carla_module = self.FakeCarla(world)
            config = trace03.DiagnosticConfig(
                frames=2,
                drain_seconds=0.0,
                output_dir=Path(temporary_directory),
            )

            report = trace03.run_diagnostic(config, carla_module)

            self.assertEqual(len(report["world_tick_snapshot_timeline"]), 2)
            self.assertTrue(
                all(
                    event["tick_snapshot_match"]
                    for event in report["world_tick_snapshot_timeline"]
                )
            )
            self.assertEqual(
                [len(report["per_sensor_delivery"][name]["observed_callback_frame_ids"])
                 for name in trace03.SENSOR_BLUEPRINTS],
                [2, 2, 2],
            )
            self.assertTrue(
                all(
                    outcome["returned_successfully"]
                    for outcome in report["listener_outcomes"].values()
                )
            )
            self.assertEqual(world.settings.synchronous_mode, False)
            self.assertIsNone(world.settings.fixed_delta_seconds)
            self.assertTrue(all(sensor.stopped and sensor.destroyed for sensor in world.sensors))
            self.assertTrue(world.vehicle is not None and world.vehicle.destroyed)
            self.assertFalse(report["cleanup_errors"])
            for blueprint_id in trace03.SENSOR_BLUEPRINTS.values():
                self.assertEqual(
                    world.sensor_attributes[blueprint_id],
                    {
                        "image_size_x": "1280",
                        "image_size_y": "720",
                        "fov": "90.0",
                        "sensor_tick": "0.05",
                    },
                )
                transform = world.sensor_transforms[blueprint_id]
                self.assertEqual(
                    (transform.location.x, transform.location.y, transform.location.z),
                    (1.5, 0.0, 1.4),
                )
                self.assertEqual(
                    (
                        transform.rotation.pitch,
                        transform.rotation.yaw,
                        transform.rotation.roll,
                    ),
                    (0.0, 0.0, 0.0),
                )

            first_tick = world.order.index("tick")
            self.assertTrue(
                all(
                    world.order.index(f"listen:{sensor.name}") < first_tick
                    for sensor in world.sensors
                )
            )
            report_path = Path(report["report_path"])
            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["configuration"]["frames"], 2)
            self.assertEqual(len(persisted["sensor_callback_timeline"]), 6)

    def test_cleanup_records_errors_and_still_restores_settings(self) -> None:
        class FailingSensor:
            def __init__(self) -> None:
                self.destroyed = False

            def stop(self) -> None:
                raise RuntimeError("stop failed")

            def destroy(self) -> bool:
                self.destroyed = True
                return True

        world = self.FakeWorld()
        original_settings = world.get_settings()
        capture_settings = world.get_settings()
        capture_settings.synchronous_mode = True
        capture_settings.fixed_delta_seconds = trace03.FIXED_DELTA_SECONDS
        world.apply_settings(capture_settings)
        sensor = FailingSensor()

        errors = trace03._cleanup_resources(
            world,
            original_settings,
            {"rgb": sensor},
            None,
        )

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["operation"], "sensor[rgb].stop")
        self.assertTrue(sensor.destroyed)
        self.assertFalse(world.settings.synchronous_mode)
        self.assertIsNone(world.settings.fixed_delta_seconds)

    def test_report_serializes_and_refuses_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            report = trace03.build_report(
                trace03.DiagnosticConfig(output_dir=output_dir),
                {"map_name": trace03.REQUIRED_MAP},
                {},
                [],
                [],
                {"capture_seconds": None, "drain": None},
                [],
            )
            timestamp = datetime(2026, 12, 6, tzinfo=timezone.utc)

            report_path = trace03.write_report(report, output_dir, now=timestamp)
            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertIn("world_tick_snapshot_timeline", persisted)
            self.assertIn("per_sensor_delivery", persisted)
            self.assertIn("cleanup_errors", persisted)
            self.assertTrue(report_path.name.startswith("trace03_sensor_delivery_"))
            with self.assertRaises(FileExistsError):
                trace03.write_report(report, output_dir, now=timestamp)


if __name__ == "__main__":
    unittest.main()
