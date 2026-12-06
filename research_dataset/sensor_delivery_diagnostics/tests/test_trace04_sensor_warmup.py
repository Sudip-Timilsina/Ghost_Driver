"""Offline tests for the standalone TRACE04 warm-up diagnostic."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from research_dataset.sensor_delivery_diagnostics import trace04_sensor_warmup as trace04


class CallbackAndAnalysisTests(unittest.TestCase):
    def test_records_unbounded_callback_events_with_raw_timestamps(self) -> None:
        recorder = trace04.CallbackEventRecorder()
        callback = recorder.callback("rgb")
        for frame_id in range(1200):
            callback(
                SimpleNamespace(frame=frame_id, timestamp=frame_id * 0.05)
            )

        events = recorder.snapshot()
        self.assertEqual(len(events), 1200)
        self.assertEqual(events[0]["frame_id"], 0)
        self.assertEqual(events[-1]["frame_id"], 1199)
        self.assertAlmostEqual(events[23]["simulation_timestamp"], 1.15)
        self.assertTrue(
            all(isinstance(event["monotonic_arrival_time"], float) for event in events)
        )

    def test_separates_windows_and_reports_missing_duplicate_and_order(self) -> None:
        ticks = [
            {"phase": "warmup", "tick_frame_id": 1, "tick_return_monotonic": 1.0,
             "snapshot_observed_monotonic": 1.01},
            {"phase": "warmup", "tick_frame_id": 2, "tick_return_monotonic": 2.0,
             "snapshot_observed_monotonic": 2.01},
            {"phase": "measured", "tick_frame_id": 3, "tick_return_monotonic": 3.0,
             "snapshot_observed_monotonic": 3.01},
            {"phase": "measured", "tick_frame_id": 4, "tick_return_monotonic": 4.0,
             "snapshot_observed_monotonic": 4.01},
        ]
        callbacks = [
            {"sensor_name": "rgb", "frame_id": 1, "simulation_timestamp": 0.05,
             "monotonic_arrival_time": 10.0},
            {"sensor_name": "rgb", "frame_id": 2, "simulation_timestamp": 0.10,
             "monotonic_arrival_time": 10.1},
            {"sensor_name": "rgb", "frame_id": 2, "simulation_timestamp": 0.10,
             "monotonic_arrival_time": 10.2},
            {"sensor_name": "rgb", "frame_id": 1, "simulation_timestamp": 0.05,
             "monotonic_arrival_time": 10.3},
            {"sensor_name": "rgb", "frame_id": 3, "simulation_timestamp": 0.15,
             "monotonic_arrival_time": 10.4},
        ]

        report = trace04.build_report(
            trace04.DiagnosticConfig(),
            {},
            {},
            ticks,
            callbacks,
            {},
            [],
        )

        warmup_rgb = report["warmup_window"]["per_sensor_delivery"]["rgb"]
        self.assertEqual(warmup_rgb["missing_frame_ids"], [])
        self.assertEqual(warmup_rgb["duplicate_frame_ids"], [2, 1])
        self.assertEqual(warmup_rgb["out_of_order_frame_ids"], [1])
        self.assertEqual(warmup_rgb["observed_callback_frame_ids"], [1, 2, 2, 1])
        measured_rgb = report["measured_window"]["per_sensor_delivery"]["rgb"]
        self.assertEqual(measured_rgb["missing_frame_ids"], [4])
        self.assertEqual(measured_rgb["observed_callback_frame_ids"], [3])
        self.assertEqual(
            report["warmup_window"]["sensor_callback_timeline"][-1]["frame_id"],
            1,
        )
        self.assertEqual(
            report["measured_window"]["sensor_callback_timeline"][0]["frame_id"],
            3,
        )
        self.assertEqual(
            len(report["warmup_window"]["per_sensor_delivery"]["depth"]["missing_frame_ids"]),
            2,
        )


class ListenerTests(unittest.TestCase):
    def test_records_listener_return_and_exception_outcomes(self) -> None:
        class Sensor:
            def __init__(self, error: Exception | None = None) -> None:
                self.error = error

            def listen(self, _callback: Any) -> None:
                if self.error:
                    raise self.error

        success = trace04.register_sensor_listener("rgb", Sensor(), lambda _item: None)
        failure = trace04.register_sensor_listener(
            "depth",
            Sensor(ValueError("listen failed")),
            lambda _item: None,
        )
        self.assertTrue(success["invoked"])
        self.assertTrue(success["returned_successfully"])
        self.assertFalse(failure["returned_successfully"])
        self.assertEqual(failure["raised_exception"]["type"], "ValueError")
        self.assertEqual(failure["raised_exception"]["message"], "listen failed")


class DiagnosticRunTests(unittest.TestCase):
    class FakeActor:
        def __init__(self, world: Any, name: str) -> None:
            self.world = world
            self.name = name
            self.callback: Any = None
            self.stopped = False
            self.destroyed = False

        def listen(self, callback: Any) -> None:
            self.world.events.append(f"listen:{self.name}")
            self.callback = callback

        def stop(self) -> None:
            self.stopped = True

        def destroy(self) -> bool:
            self.destroyed = True
            return True

    class Blueprint:
        def __init__(self, blueprint_id: str) -> None:
            self.id = blueprint_id
            self.attributes: dict[str, str] = {}

        def set_attribute(self, name: str, value: str) -> None:
            self.attributes[name] = value

    class BlueprintLibrary:
        def find(self, blueprint_id: str) -> Any:
            return DiagnosticRunTests.Blueprint(blueprint_id)

    class WorldMap:
        name = "Town10HD_Opt"

        @staticmethod
        def get_spawn_points() -> list[str]:
            return ["spawn"]

    class World:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(
                synchronous_mode=False,
                fixed_delta_seconds=None,
            )
            self.frame = 0
            self.events: list[str] = []
            self.sensors: list[Any] = []
            self.vehicle: Any = None
            self.blueprints: dict[str, dict[str, str]] = {}

        def get_map(self) -> Any:
            return DiagnosticRunTests.WorldMap()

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

        def get_blueprint_library(self) -> Any:
            return DiagnosticRunTests.BlueprintLibrary()

        def try_spawn_actor(self, _blueprint: Any, _point: Any) -> Any:
            self.vehicle = DiagnosticRunTests.FakeActor(self, "vehicle")
            return self.vehicle

        def spawn_actor(
            self,
            blueprint: Any,
            _transform: Any,
            attach_to: Any,
            attachment_type: Any,
        ) -> Any:
            if attach_to is not self.vehicle or attachment_type != "rigid":
                raise AssertionError("Camera must be rigidly attached to vehicle")
            self.blueprints[blueprint.id] = dict(blueprint.attributes)
            sensor = DiagnosticRunTests.FakeActor(self, blueprint.id)
            self.sensors.append(sensor)
            return sensor

        def tick(self, _timeout: float) -> int:
            if sum(event.startswith("listen:") for event in self.events) != 3:
                raise AssertionError("Every listener must precede the first tick")
            phase = "warmup" if self.frame < 2 else "measured"
            self.events.append(f"tick:{phase}")
            self.frame += 1
            for sensor in self.sensors:
                sensor.callback(
                    SimpleNamespace(
                        frame=self.frame,
                        timestamp=self.frame * trace04.FIXED_DELTA_SECONDS,
                    )
                )
            return self.frame

        def get_snapshot(self) -> Any:
            return SimpleNamespace(
                frame=self.frame,
                timestamp=SimpleNamespace(
                    elapsed_seconds=self.frame * trace04.FIXED_DELTA_SECONDS
                ),
            )

    class Client:
        def __init__(self, world: Any) -> None:
            self.world = world

        def set_timeout(self, _timeout: float) -> None:
            pass

        @staticmethod
        def get_client_version() -> str:
            return trace04.REQUIRED_CARLA_VERSION

        @staticmethod
        def get_server_version() -> str:
            return trace04.REQUIRED_CARLA_VERSION

        def get_world(self) -> Any:
            return self.world

    class Carla:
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
            self.client = DiagnosticRunTests.Client(world)

        def Client(self, _host: str, _port: int) -> Any:
            return self.client

    def test_run_captures_two_windows_drains_and_restores_world(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            world = self.World()
            config = trace04.DiagnosticConfig(
                warmup_frames=2,
                measured_frames=3,
                warmup_drain_seconds=0,
                measured_drain_seconds=0,
                output_dir=Path(temporary_directory),
            )
            report = trace04.run_diagnostic(config, self.Carla(world))

            self.assertEqual(
                [event["phase"] for event in report["world_tick_snapshot_timeline"]],
                ["warmup", "warmup", "measured", "measured", "measured"],
            )
            self.assertTrue(
                all(
                    event["tick_snapshot_match"]
                    for event in report["world_tick_snapshot_timeline"]
                )
            )
            self.assertEqual(
                len(report["warmup_window"]["sensor_callback_timeline"]),
                6,
            )
            self.assertEqual(
                len(report["measured_window"]["sensor_callback_timeline"]),
                9,
            )
            self.assertEqual(
                len(report["warmup_window"]["per_sensor_delivery"]["rgb"]["observed_callback_frame_ids"]),
                2,
            )
            self.assertTrue(
                all(outcome["returned_successfully"]
                    for outcome in report["listener_outcomes"].values())
            )
            self.assertFalse(world.settings.synchronous_mode)
            self.assertIsNone(world.settings.fixed_delta_seconds)
            self.assertTrue(all(sensor.stopped and sensor.destroyed for sensor in world.sensors))
            self.assertTrue(world.vehicle.destroyed)
            self.assertFalse(report["cleanup_errors"])
            self.assertEqual(
                len(world.events),
                8,
            )
            for blueprint_id in trace04.SENSOR_BLUEPRINTS.values():
                self.assertEqual(
                    world.blueprints[blueprint_id],
                    {
                        "image_size_x": "1280",
                        "image_size_y": "720",
                        "fov": "90.0",
                        "sensor_tick": "0.05",
                    },
                )
            persisted = json.loads(
                Path(report["report_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(persisted["configuration"]["warmup_frames"], 2)

    def test_warmup_callback_is_classified_by_frame_after_later_drain(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            world = self.World()
            config = trace04.DiagnosticConfig(
                warmup_frames=1,
                measured_frames=1,
                warmup_drain_seconds=0,
                measured_drain_seconds=0,
                output_dir=Path(temporary_directory),
            )
            original_drain = trace04.wait_for_callback_drain
            drain_calls = 0

            def delayed_warmup_drain(seconds: float) -> dict[str, float]:
                nonlocal drain_calls
                drain_calls += 1
                if drain_calls == 2:
                    for sensor in world.sensors:
                        sensor.callback(
                            SimpleNamespace(frame=1, timestamp=0.05)
                        )
                return original_drain(seconds)

            with patch.object(
                trace04,
                "wait_for_callback_drain",
                side_effect=delayed_warmup_drain,
            ):
                report = trace04.run_diagnostic(config, self.Carla(world))

            warmup_ids = report["warmup_window"]["per_sensor_delivery"]["rgb"][
                "observed_callback_frame_ids"
            ]
            measured_ids = report["measured_window"]["per_sensor_delivery"]["rgb"][
                "observed_callback_frame_ids"
            ]
            self.assertEqual(warmup_ids, [1, 1])
            self.assertEqual(measured_ids, [2])

    def test_report_refuses_overwrite_and_cleanup_restores_settings_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            report = trace04.build_report(
                trace04.DiagnosticConfig(output_dir=output_dir),
                {},
                {},
                [],
                [],
                {},
                [],
            )
            timestamp = datetime(2026, 12, 6, tzinfo=timezone.utc)
            written = trace04.write_report(report, output_dir, now=timestamp)
            self.assertTrue(written.exists())
            with self.assertRaises(FileExistsError):
                trace04.write_report(report, output_dir, now=timestamp)

        world = self.World()
        original_settings = world.get_settings()
        changed_settings = world.get_settings()
        changed_settings.synchronous_mode = True
        changed_settings.fixed_delta_seconds = trace04.FIXED_DELTA_SECONDS
        world.apply_settings(changed_settings)
        errors = trace04._cleanup_resources(world, original_settings, {}, None)
        self.assertEqual(errors, [])
        self.assertFalse(world.settings.synchronous_mode)
        self.assertIsNone(world.settings.fixed_delta_seconds)


if __name__ == "__main__":
    unittest.main()
