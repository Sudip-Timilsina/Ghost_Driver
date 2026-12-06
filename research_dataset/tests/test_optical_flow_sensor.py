"""Isolated CARLA 0.9.16 optical-flow sensor validation pilot.

Run with the CARLA 0.9.16 server at 127.0.0.1:2000 and a matching Python API.
Set CARLA_FLOW_OUTPUT_DIR to choose where raw measurements and the report go.
"""

from __future__ import annotations

import colorsys
import json
import math
import os
import re
import struct
import sys
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any


HOST = "127.0.0.1"
PORT = 2000
CLIENT_TIMEOUT_SECONDS = 10.0
FRAME_TIMEOUT_SECONDS = 10.0
FIXED_DELTA_SECONDS = 0.05
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
FIELD_OF_VIEW = 90.0
STATIONARY_FRAMES = 4
MOVEMENT_FRAMES = 12
CONTROLLED_LOCAL_SPEED_MPS = 2.0
SETTLE_TIMEOUT_SECONDS = 10.0
SETTLE_REQUIRED_FRAMES = 5
SETTLE_MAX_SPEED_MPS = 0.05
SETTLE_MAX_FRAME_DISPLACEMENT_M = 0.005


def _forward_planar_displacement(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    heading_x: float,
    heading_y: float,
) -> float:
    heading_length = math.hypot(heading_x, heading_y)
    if heading_length <= 1e-8:
        raise ValueError("The ego vehicle has no measurable ground-plane heading.")
    return (
        (end_x - start_x) * heading_x + (end_y - start_y) * heading_y
    ) / heading_length


def _wait_for_vehicle_settled(world: Any, vehicle: Any) -> dict[str, Any]:
    previous_location = None
    stable_frames = 0
    max_frames = math.ceil(SETTLE_TIMEOUT_SECONDS / FIXED_DELTA_SECONDS)
    last_frame = None
    last_location = None
    last_velocity = None

    for frame_index in range(1, max_frames + 1):
        last_frame = world.tick(seconds=CLIENT_TIMEOUT_SECONDS)
        transform = vehicle.get_transform()
        location = transform.location
        velocity = vehicle.get_velocity()
        last_location = (float(location.x), float(location.y), float(location.z))
        last_velocity = (float(velocity.x), float(velocity.y), float(velocity.z))
        speed = math.sqrt(sum(component * component for component in last_velocity))

        if previous_location is None:
            frame_displacement = math.inf
        else:
            frame_displacement = math.sqrt(
                sum(
                    (current - previous) ** 2
                    for current, previous in zip(last_location, previous_location)
                )
            )

        if (
            speed <= SETTLE_MAX_SPEED_MPS
            and frame_displacement <= SETTLE_MAX_FRAME_DISPLACEMENT_M
        ):
            stable_frames += 1
            if stable_frames >= SETTLE_REQUIRED_FRAMES:
                return {
                    "settled": True,
                    "simulation_frames": frame_index,
                    "last_frame_id": int(last_frame),
                    "location_m": {
                        "x": last_location[0],
                        "y": last_location[1],
                        "z": last_location[2],
                    },
                    "velocity_mps": {
                        "x": last_velocity[0],
                        "y": last_velocity[1],
                        "z": last_velocity[2],
                    },
                    "stable_frames_required": SETTLE_REQUIRED_FRAMES,
                    "maximum_speed_mps": SETTLE_MAX_SPEED_MPS,
                    "maximum_frame_displacement_m": SETTLE_MAX_FRAME_DISPLACEMENT_M,
                }
        else:
            stable_frames = 0

        previous_location = last_location

    raise TimeoutError(
        "Ego vehicle did not settle within "
        f"{SETTLE_TIMEOUT_SECONDS:.1f} simulation seconds; "
        f"last frame={last_frame}, location={last_location}, "
        f"velocity={last_velocity}, stable frames={stable_frames}."
    )


def _version_is_0916(version: str) -> bool:
    return re.match(r"^0\.9\.16(?:$|[-+])", version) is not None


class MovementValidationTests(unittest.TestCase):
    def test_vertical_settling_does_not_count_as_forward_motion(self) -> None:
        displacement = _forward_planar_displacement(
            start_x=-64.6448,
            start_y=24.4710,
            end_x=-64.6448,
            end_y=24.4710,
            heading_x=1.0,
            heading_y=0.0,
        )
        self.assertEqual(displacement, 0.0)

    def test_forward_ground_plane_motion_is_detected(self) -> None:
        displacement = _forward_planar_displacement(
            start_x=0.0,
            start_y=0.0,
            end_x=0.2,
            end_y=0.0,
            heading_x=1.0,
            heading_y=0.0,
        )
        self.assertAlmostEqual(displacement, 0.2)

    def test_settling_waits_through_vertical_motion(self) -> None:
        class FakeWorld:
            frame = 100

            def tick(self, seconds: float) -> int:
                self.frame += 1
                return self.frame

        class FakeVehicle:
            def __init__(self) -> None:
                self.index = 0
                self.states = [
                    ((0.0, 0.0, 0.5), (0.0, 0.0, -2.0)),
                    ((0.0, 0.0, 0.4), (0.0, 0.0, -1.0)),
                    *[
                        ((0.0, 0.0, 0.3), (0.0, 0.0, 0.0))
                        for _ in range(SETTLE_REQUIRED_FRAMES + 1)
                    ],
                ]

            def get_transform(self) -> Any:
                location, _ = self.states[self.index]
                return SimpleNamespace(
                    location=SimpleNamespace(
                        x=location[0], y=location[1], z=location[2]
                    )
                )

            def get_velocity(self) -> Any:
                _, velocity = self.states[self.index]
                self.index += 1
                return SimpleNamespace(x=velocity[0], y=velocity[1], z=velocity[2])

        result = _wait_for_vehicle_settled(FakeWorld(), FakeVehicle())
        self.assertTrue(result["settled"])
        self.assertEqual(result["simulation_frames"], 3 + SETTLE_REQUIRED_FRAMES)
        self.assertEqual(result["location_m"]["z"], 0.3)


def _version_components(raw_data: bytes, width: int, height: int) -> dict[str, Any]:
    expected_bytes = width * height * 2 * 4
    if len(raw_data) != expected_bytes:
        raise AssertionError(
            "Optical-flow byte count does not match the documented two-float32 "
            f"layout: got {len(raw_data)}, expected {expected_bytes}."
        )

    minima = [math.inf, math.inf]
    maxima = [-math.inf, -math.inf]
    finite_counts = [0, 0]
    non_finite_counts = [0, 0]
    for vx, vy in struct.iter_unpack("<ff", raw_data):
        for component, value in enumerate((vx, vy)):
            if math.isfinite(value):
                minima[component] = min(minima[component], value)
                maxima[component] = max(maxima[component], value)
                finite_counts[component] += 1
            else:
                non_finite_counts[component] += 1

    return {
        "dtype": "little-endian float32",
        "shape": [height, width, 2],
        "component_layout": ["vx", "vy"],
        "finite_range": [
            {"min": minima[i] if finite_counts[i] else None,
             "max": maxima[i] if finite_counts[i] else None}
            for i in range(2)
        ],
        "finite_value_counts": finite_counts,
        "non_finite_value_counts": non_finite_counts,
        "documented_encoded_range_per_component": [-2.0, 2.0],
        "documented_pixel_scale": {
            "x_pixels": "vx * image_width",
            "y_pixels": "vy * image_height",
        },
    }


def _write_flow_preview(
    path: Path, raw_data: bytes, width: int, height: int
) -> None:
    """Write a diagnostic color wheel using CARLA's documented image-size scale."""
    max_magnitude = 2.0 * math.hypot(width, height)
    pixels = bytearray(width * height * 3)
    offset = 0
    for vx, vy in struct.iter_unpack("<ff", raw_data):
        if math.isfinite(vx) and math.isfinite(vy):
            dx = vx * width
            dy = vy * height
            magnitude = math.hypot(dx, dy)
            hue = (math.atan2(dy, dx) / (2.0 * math.pi)) % 1.0
            saturation = min(magnitude / max_magnitude, 1.0)
            red, green, blue = colorsys.hsv_to_rgb(hue, saturation, 1.0)
            pixels[offset] = round(red * 255)
            pixels[offset + 1] = round(green * 255)
            pixels[offset + 2] = round(blue * 255)
        offset += 3

    with path.open("wb") as preview:
        preview.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        preview.write(pixels)


class _FrameMeasurements:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._images: dict[str, dict[int, Any]] = {"rgb": {}, "flow": {}}

    def callback(self, sensor_name: str):
        def receive(measurement: Any) -> None:
            with self._condition:
                self._images[sensor_name][measurement.frame] = measurement
                self._condition.notify_all()

        return receive

    def wait_for_pair(self, frame_id: int) -> tuple[Any, Any]:
        deadline = time.monotonic() + FRAME_TIMEOUT_SECONDS
        with self._condition:
            while (
                frame_id not in self._images["rgb"]
                or frame_id not in self._images["flow"]
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    received = {
                        name: sorted(frames)
                        for name, frames in self._images.items()
                    }
                    raise TimeoutError(
                        f"Timed out waiting for RGB and flow frame {frame_id}; "
                        f"pending sensor frames: {received}."
                    )
                self._condition.wait(remaining)

            rgb = self._images["rgb"].pop(frame_id)
            flow = self._images["flow"].pop(frame_id)
            for frames in self._images.values():
                for stale_frame in [key for key in frames if key < frame_id]:
                    del frames[stale_frame]
            return rgb, flow


class OpticalFlowSensorPilotTest(unittest.TestCase):
    def test_synchronized_stationary_and_controlled_motion_capture(self) -> None:
        try:
            import carla
        except ImportError as error:
            self.fail(
                "The CARLA Python API is unavailable. Install the CARLA 0.9.16 "
                "client matching the server before running this pilot."
            )

        client = None
        world = None
        original_settings = None
        vehicle: Any | None = None
        constant_velocity_enabled = False
        actors: list[Any] = []
        sensors: list[Any] = []
        output_dir: Path | None = None

        try:
            client = carla.Client(HOST, PORT)
            client.set_timeout(CLIENT_TIMEOUT_SECONDS)
            client_version = client.get_client_version()
            server_version = client.get_server_version()
            if not _version_is_0916(client_version):
                raise RuntimeError(
                    f"Expected CARLA Python API 0.9.16; got {client_version!r}."
                )
            if not _version_is_0916(server_version):
                raise RuntimeError(
                    f"Expected CARLA server 0.9.16; got {server_version!r}."
                )

            world = client.get_world()
            original_settings = world.get_settings()
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
            world.apply_settings(settings)

            blueprint_library = world.get_blueprint_library()
            vehicle_blueprints = blueprint_library.filter("vehicle.*")
            if not vehicle_blueprints:
                raise RuntimeError("The CARLA world has no vehicle blueprints.")
            vehicle_blueprint = next(
                (
                    blueprint
                    for blueprint in vehicle_blueprints
                    if blueprint.id == "vehicle.tesla.model3"
                ),
                sorted(vehicle_blueprints, key=lambda blueprint: blueprint.id)[0],
            )

            for spawn_point in world.get_map().get_spawn_points():
                vehicle = world.try_spawn_actor(vehicle_blueprint, spawn_point)
                if vehicle is not None:
                    break
            if vehicle is None:
                raise RuntimeError("Could not spawn the ego vehicle at any spawn point.")
            actors.append(vehicle)
            vehicle.set_autopilot(False)
            vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True)
            )
            stabilization = _wait_for_vehicle_settled(world, vehicle)

            camera_transform = carla.Transform(
                carla.Location(x=1.5, z=1.4),
                carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0),
            )
            rgb_blueprint = blueprint_library.find("sensor.camera.rgb")
            flow_blueprint = blueprint_library.find("sensor.camera.optical_flow")
            for blueprint in (rgb_blueprint, flow_blueprint):
                blueprint.set_attribute("image_size_x", str(IMAGE_WIDTH))
                blueprint.set_attribute("image_size_y", str(IMAGE_HEIGHT))
                blueprint.set_attribute("fov", str(FIELD_OF_VIEW))

            rgb_sensor = world.spawn_actor(
                rgb_blueprint, camera_transform, attach_to=vehicle
            )
            sensors.append(rgb_sensor)
            flow_sensor = world.spawn_actor(
                flow_blueprint, camera_transform, attach_to=vehicle
            )
            sensors.append(flow_sensor)

            frame_measurements = _FrameMeasurements()
            rgb_sensor.listen(frame_measurements.callback("rgb"))
            flow_sensor.listen(frame_measurements.callback("flow"))

            configured_output = os.environ.get("CARLA_FLOW_OUTPUT_DIR")
            if configured_output:
                output_dir = Path(configured_output).expanduser().resolve()
            else:
                output_dir = (
                    Path(__file__).resolve().parents[1]
                    / "runs"
                    / f"optical_flow_pilot_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
                )
            output_dir.mkdir(parents=True, exist_ok=False)

            capture_records: list[dict[str, Any]] = []
            preview_written = False

            def capture(phase: str, index: int) -> None:
                nonlocal preview_written
                frame_id = world.tick(seconds=CLIENT_TIMEOUT_SECONDS)
                rgb, flow = frame_measurements.wait_for_pair(frame_id)
                if rgb.frame != flow.frame or rgb.frame != frame_id:
                    raise AssertionError(
                        f"Frame mismatch: tick={frame_id}, RGB={rgb.frame}, "
                        f"flow={flow.frame}."
                    )
                if abs(float(rgb.timestamp) - float(flow.timestamp)) > 1e-6:
                    raise AssertionError(
                        f"Sensor timestamps differ on frame {frame_id}: "
                        f"RGB={rgb.timestamp}, flow={flow.timestamp}."
                    )
                if (rgb.width, rgb.height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
                    raise AssertionError(
                        f"Unexpected RGB resolution: {rgb.width}x{rgb.height}."
                    )
                if (flow.width, flow.height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
                    raise AssertionError(
                        f"Unexpected flow resolution: {flow.width}x{flow.height}."
                    )
                if len(rgb.raw_data) != IMAGE_WIDTH * IMAGE_HEIGHT * 4:
                    raise AssertionError(
                        f"Unexpected RGB raw byte count: {len(rgb.raw_data)}."
                    )

                stem = f"{phase}_{index:03d}_frame_{frame_id:08d}"
                rgb_path = output_dir / f"{stem}.rgb.bgra"
                flow_path = output_dir / f"{stem}.flow.f32"
                rgb_path.write_bytes(bytes(rgb.raw_data))
                flow_path.write_bytes(bytes(flow.raw_data))
                flow_description = _version_components(
                    bytes(flow.raw_data), IMAGE_WIDTH, IMAGE_HEIGHT
                )

                if phase == "controlled_motion" and not preview_written:
                    _write_flow_preview(
                        output_dir / "controlled_motion_flow_preview.ppm",
                        bytes(flow.raw_data),
                        IMAGE_WIDTH,
                        IMAGE_HEIGHT,
                    )
                    preview_written = True

                ego_transform = vehicle.get_transform()
                location = ego_transform.location
                rotation = ego_transform.rotation
                velocity = vehicle.get_velocity()
                control = vehicle.get_control()
                capture_records.append(
                    {
                        "phase": phase,
                        "frame_id": int(frame_id),
                        "simulation_timestamp_seconds": float(rgb.timestamp),
                        "rgb_timestamp_seconds": float(rgb.timestamp),
                        "flow_timestamp_seconds": float(flow.timestamp),
                        "ego_location_m": {
                            "x": float(location.x),
                            "y": float(location.y),
                            "z": float(location.z),
                        },
                        "ego_rotation_degrees": {
                            "pitch": float(rotation.pitch),
                            "yaw": float(rotation.yaw),
                            "roll": float(rotation.roll),
                        },
                        "ego_velocity_mps": {
                            "x": float(velocity.x),
                            "y": float(velocity.y),
                            "z": float(velocity.z),
                        },
                        "ego_control": {
                            "throttle": float(control.throttle),
                            "steer": float(control.steer),
                            "brake": float(control.brake),
                            "hand_brake": bool(control.hand_brake),
                            "reverse": bool(control.reverse),
                            "manual_gear_shift": bool(control.manual_gear_shift),
                            "gear": int(control.gear),
                        },
                        "rgb_raw_file": rgb_path.name,
                        "rgb_raw_format": "BGRA uint8 bytes as received",
                        "flow_raw_file": flow_path.name,
                        "flow_representation": flow_description,
                    }
                )

            for index in range(STATIONARY_FRAMES):
                capture("stationary", index)

            start_transform = vehicle.get_transform()
            start_location = start_transform.location
            forward_vector = start_transform.get_forward_vector()
            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    steer=0.0,
                    brake=0.0,
                    hand_brake=False,
                )
            )
            vehicle.enable_constant_velocity(
                carla.Vector3D(
                    x=CONTROLLED_LOCAL_SPEED_MPS,
                    y=0.0,
                    z=0.0,
                )
            )
            constant_velocity_enabled = True
            for index in range(MOVEMENT_FRAMES):
                capture("controlled_motion", index)
            vehicle.disable_constant_velocity()
            constant_velocity_enabled = False
            vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True)
            )
            end_location = vehicle.get_transform().location
            forward_displacement = _forward_planar_displacement(
                start_location.x,
                start_location.y,
                end_location.x,
                end_location.y,
                forward_vector.x,
                forward_vector.y,
            )
            planar_displacement = math.hypot(
                end_location.x - start_location.x,
                end_location.y - start_location.y,
            )
            vertical_displacement = end_location.z - start_location.z
            movement_check_passed = forward_displacement > 0.05

            report = {
                "pilot": "CARLA 0.9.16 optical-flow sensor validation",
                "validation_status": "NOT_VALIDATED",
                "capture_status": (
                    "movement_check_passed"
                    if movement_check_passed
                    else "movement_check_failed"
                ),
                "validation_note": (
                    "Sensor output, encoding observations, synchronization, and "
                    "controlled ego movement do not establish optical-flow "
                    "ground-truth accuracy, direction, or pixel alignment."
                ),
                "endpoint": f"{HOST}:{PORT}",
                "client_version": client_version,
                "server_version": server_version,
                "world_settings": {
                    "synchronous_mode": True,
                    "fixed_delta_seconds": FIXED_DELTA_SECONDS,
                },
                "ego_vehicle_blueprint": vehicle_blueprint.id,
                "ego_stabilization": stabilization,
                "camera": {
                    "resolution": [IMAGE_WIDTH, IMAGE_HEIGHT],
                    "horizontal_fov_degrees": FIELD_OF_VIEW,
                    "mounting_transform_relative_to_ego": {
                        "location_m": {"x": 1.5, "y": 0.0, "z": 1.4},
                        "rotation_degrees": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
                    },
                    "rgb_raw_format": "BGRA uint8 bytes",
                },
                "optical_flow_encoding_documentation": {
                    "dtype_and_layout": (
                        "Two little-endian float32 values (vx, vy) per pixel; "
                        "interpreted shape [height, width, 2]."
                    ),
                    "documented_component_range": [-2.0, 2.0],
                    "documented_pixel_conversion": {
                        "x_pixels": "vx * image_width",
                        "y_pixels": "vy * image_height",
                    },
                    "references": [
                        "https://carla.readthedocs.io/en/0.9.16/ref_sensors/#optical-flow-camera",
                        "https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/ros2/publishers/CarlaOpticalFlowCameraPublisher.cpp",
                    ],
                    "empirical_encoding_confirmation": False,
                },
                "sequence": {
                    "stationary_frames": STATIONARY_FRAMES,
                    "controlled_motion_frames": MOVEMENT_FRAMES,
                    "controlled_motion_command": {
                        "method": "vehicle.enable_constant_velocity",
                        "velocity_local_mps": {
                            "x": CONTROLLED_LOCAL_SPEED_MPS,
                            "y": 0.0,
                            "z": 0.0,
                        },
                        "note": (
                            "CARLA applies this velocity in vehicle-local space; "
                            "it is used to induce controlled motion for sensor "
                            "validation, not to test throttle or drivetrain response."
                        ),
                    },
                    "ego_ground_plane_forward_displacement_m": forward_displacement,
                    "ego_ground_plane_displacement_m": planar_displacement,
                    "ego_vertical_displacement_m": vertical_displacement,
                    "movement_check": {
                        "passed": movement_check_passed,
                        "minimum_forward_displacement_m": 0.05,
                    },
                    "frame_id_source": "CARLA world.tick() matched to each sensor measurement.frame",
                    "captures": capture_records,
                },
                "preview": {
                    "file": "controlled_motion_flow_preview.ppm",
                    "generated": preview_written,
                    "interpretation": (
                        "Diagnostic HSV color wheel; direction hue and magnitude "
                        "saturation use the documented image-size conversion. "
                        "Not a validated pixel-displacement ground-truth image."
                    ),
                },
            }
            report_path = output_dir / "pilot_report.json"
            report_path.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(f"CARLA optical-flow pilot outputs: {output_dir}")
            self.assertTrue(
                preview_written,
                f"No optical-flow preview was generated. See {report_path}.",
            )
            self.assertGreater(
                forward_displacement,
                0.05,
                "The controlled-velocity sequence did not move the ego forward "
                "in the ground plane "
                f"(forward={forward_displacement:.4f} m, "
                f"planar={planar_displacement:.4f} m, "
                f"vertical={vertical_displacement:.4f} m). "
                f"Inspect the per-frame pose, velocity, and actual controls in "
                f"{report_path}.",
            )
        finally:
            cleanup_errors: list[str] = []
            if vehicle is not None and constant_velocity_enabled:
                try:
                    vehicle.disable_constant_velocity()
                except Exception as error:
                    cleanup_errors.append(f"constant velocity disable failed: {error}")
            for sensor in sensors:
                try:
                    sensor.stop()
                except Exception as error:
                    cleanup_errors.append(f"sensor stop failed: {error}")
            for actor in reversed(actors):
                try:
                    actor.destroy()
                except Exception as error:
                    cleanup_errors.append(f"actor destroy failed: {error}")
            if world is not None and original_settings is not None:
                try:
                    world.apply_settings(original_settings)
                except Exception as error:
                    cleanup_errors.append(f"world settings restore failed: {error}")

            if cleanup_errors:
                active_error = sys.exc_info()[1]
                message = "CARLA pilot cleanup failed: " + "; ".join(cleanup_errors)
                if active_error is not None:
                    raise RuntimeError(message) from active_error
                raise RuntimeError(message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
