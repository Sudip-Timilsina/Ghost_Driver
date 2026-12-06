
"""CARLA 0.9.16 optical-flow pilot v2.

Validates:
- Vehicle settling before stationary capture.
- Actual horizontal vehicle movement.
- Vehicle velocity and orientation recording.
- RGB/optical-flow frame synchronization.
- Raw sensor data preservation.

This does NOT establish optical-flow ground-truth accuracy.
"""

from __future__ import annotations

import json
import math
import os
import queue
import re
import struct
import threading
import time
import unittest

from datetime import datetime, timezone
from pathlib import Path


HOST = "127.0.0.1"
PORT = 2000

WIDTH = 1280
HEIGHT = 720
FOV = 90.0

FPS_DELTA = 0.05
SENSOR_TICK = 0.05

SETTLING_FRAMES = 20
STATIONARY_FRAMES = 10
MOVEMENT_FRAMES = 60

FRAME_TIMEOUT = 10.0


class SensorBuffer:
    def __init__(self):
        self.condition = threading.Condition()
        self.data = {
            "rgb": {},
            "flow": {},
        }

    def callback(self, name):
        def receive(measurement):
            with self.condition:
                self.data[name][measurement.frame] = measurement
                self.condition.notify_all()

        return receive

    def get_pair(self, frame_id):
        deadline = time.monotonic() + FRAME_TIMEOUT

        with self.condition:
            while (
                frame_id not in self.data["rgb"]
                or frame_id not in self.data["flow"]
            ):
                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    raise TimeoutError(
                        f"Missing sensor measurements for frame {frame_id}"
                    )

                self.condition.wait(remaining)

            rgb = self.data["rgb"].pop(frame_id)
            flow = self.data["flow"].pop(frame_id)

            return rgb, flow


def vector_to_dict(vector):
    return {
        "x": float(vector.x),
        "y": float(vector.y),
        "z": float(vector.z),
    }


def transform_to_dict(transform):
    return {
        "location": vector_to_dict(transform.location),
        "rotation_degrees": {
            "pitch": float(transform.rotation.pitch),
            "yaw": float(transform.rotation.yaw),
            "roll": float(transform.rotation.roll),
        },
    }


def speed_kmh(velocity):
    return math.sqrt(
        velocity.x ** 2
        + velocity.y ** 2
        + velocity.z ** 2
    ) * 3.6


def horizontal_distance(a, b):
    return math.sqrt(
        (b.x - a.x) ** 2
        + (b.y - a.y) ** 2
    )


class OpticalFlowPilotV2(unittest.TestCase):

    def test_vehicle_motion_and_sensor_capture(self):

        import carla

        client = carla.Client(HOST, PORT)
        client.set_timeout(15.0)

        client_version = client.get_client_version()
        server_version = client.get_server_version()

        if not re.match(r"^0\.9\.16(?:$|[-+])", client_version):
            self.fail(f"Unexpected client version: {client_version}")

        if not re.match(r"^0\.9\.16(?:$|[-+])", server_version):
            self.fail(f"Unexpected server version: {server_version}")

        world = client.get_world()
        original_settings = world.get_settings()

        actors = []
        sensors = []

        output_dir = None

        try:
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = FPS_DELTA
            world.apply_settings(settings)

            library = world.get_blueprint_library()

            vehicle_bp = library.find("vehicle.tesla.model3")

            vehicle = None

            for spawn_point in world.get_map().get_spawn_points():
                vehicle = world.try_spawn_actor(
                    vehicle_bp,
                    spawn_point
                )

                if vehicle is not None:
                    break

            if vehicle is None:
                self.fail("Could not spawn the ego vehicle.")

            actors.append(vehicle)
            vehicle.set_autopilot(False)

            # Hold the vehicle while it settles.
            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    brake=1.0,
                    hand_brake=True
                )
            )

            camera_transform = carla.Transform(
                carla.Location(x=1.5, z=1.4),
                carla.Rotation(
                    pitch=0.0,
                    yaw=0.0,
                    roll=0.0
                )
            )

            rgb_bp = library.find("sensor.camera.rgb")
            flow_bp = library.find("sensor.camera.optical_flow")

            for bp in (rgb_bp, flow_bp):
                bp.set_attribute("image_size_x", str(WIDTH))
                bp.set_attribute("image_size_y", str(HEIGHT))
                bp.set_attribute("fov", str(FOV))
                bp.set_attribute("sensor_tick", str(SENSOR_TICK))

            rgb_sensor = world.spawn_actor(
                rgb_bp,
                camera_transform,
                attach_to=vehicle
            )

            flow_sensor = world.spawn_actor(
                flow_bp,
                camera_transform,
                attach_to=vehicle
            )

            sensors.extend([rgb_sensor, flow_sensor])

            buffer = SensorBuffer()

            rgb_sensor.listen(buffer.callback("rgb"))
            flow_sensor.listen(buffer.callback("flow"))

            configured_dir = os.environ.get("CARLA_FLOW_OUTPUT_DIR")

            if configured_dir:
                output_dir = Path(configured_dir).expanduser().resolve()
            else:
                output_dir = (
                    Path(__file__).resolve().parents[1]
                    / "runs"
                    / (
                        "optical_flow_pilot_v2_"
                        + datetime.now(timezone.utc).strftime(
                            "%Y%m%dT%H%M%SZ"
                        )
                    )
                )

            output_dir.mkdir(parents=True, exist_ok=False)

            records = []

            def capture(phase, index):

                frame_id = world.tick()

                rgb, flow = buffer.get_pair(frame_id)

                if rgb.frame != flow.frame or rgb.frame != frame_id:
                    raise AssertionError(
                        f"Frame mismatch: {frame_id}, "
                        f"{rgb.frame}, {flow.frame}"
                    )

                if abs(rgb.timestamp - flow.timestamp) > 1e-6:
                    raise AssertionError("Sensor timestamp mismatch.")

                if (rgb.width, rgb.height) != (WIDTH, HEIGHT):
                    raise AssertionError("Unexpected RGB resolution.")

                if (flow.width, flow.height) != (WIDTH, HEIGHT):
                    raise AssertionError("Unexpected flow resolution.")

                expected_rgb_bytes = WIDTH * HEIGHT * 4
                expected_flow_bytes = WIDTH * HEIGHT * 8

                if len(rgb.raw_data) != expected_rgb_bytes:
                    raise AssertionError("Unexpected RGB byte count.")

                if len(flow.raw_data) != expected_flow_bytes:
                    raise AssertionError("Unexpected flow byte count.")

                stem = f"{phase}_{index:03d}_{frame_id:08d}"

                rgb_name = stem + ".rgb.bgra"
                flow_name = stem + ".flow.f32"

                (output_dir / rgb_name).write_bytes(
                    bytes(rgb.raw_data)
                )

                (output_dir / flow_name).write_bytes(
                    bytes(flow.raw_data)
                )

                # Check the two float32 values per pixel.
                values = struct.iter_unpack("<ff", flow.raw_data)

                finite_count = 0
                non_finite_count = 0

                for vx, vy in values:
                    if math.isfinite(vx) and math.isfinite(vy):
                        finite_count += 1
                    else:
                        non_finite_count += 1

                transform = vehicle.get_transform()
                velocity = vehicle.get_velocity()
                control = vehicle.get_control()

                records.append({
                    "phase": phase,
                    "frame_id": int(frame_id),
                    "timestamp": float(rgb.timestamp),

                    "vehicle": {
                        "transform": transform_to_dict(transform),
                        "velocity_mps": vector_to_dict(velocity),
                        "speed_kmh": speed_kmh(velocity),
                        "control": {
                            "throttle": float(control.throttle),
                            "brake": float(control.brake),
                            "steer": float(control.steer),
                            "hand_brake": bool(control.hand_brake),
                        },
                    },

                    "camera_transform": transform_to_dict(
                        rgb.transform
                    ),

                    "rgb_file": rgb_name,
                    "flow_file": flow_name,

                    "flow_validation": {
                        "finite_pixel_count": finite_count,
                        "non_finite_pixel_count": non_finite_count,
                    },
                })

            print("\nWaiting for vehicle to settle...")

            for _ in range(SETTLING_FRAMES):
                world.tick()

            print("Capturing stationary phase...")

            for index in range(STATIONARY_FRAMES):
                capture("stationary", index)

            start = vehicle.get_transform().location

            print("Starting controlled forward motion...")

            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.5,
                    steer=0.0,
                    brake=0.0,
                    hand_brake=False
                )
            )

            for index in range(MOVEMENT_FRAMES):
                capture("controlled_motion", index)

            end = vehicle.get_transform().location

            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    brake=1.0,
                    hand_brake=True
                )
            )

            horizontal_displacement = horizontal_distance(start, end)

            report = {
                "pilot": "CARLA optical-flow pilot v2",
                "validation_status": "NOT_VALIDATED",
                "client_version": client_version,
                "server_version": server_version,
                "map": world.get_map().name,

                "simulation": {
                    "synchronous_mode": True,
                    "fixed_delta_seconds": FPS_DELTA,
                    "sensor_tick": SENSOR_TICK,
                },

                "camera": {
                    "resolution": [WIDTH, HEIGHT],
                    "fov_degrees": FOV,
                    "relative_mount": {
                        "x": 1.5,
                        "y": 0.0,
                        "z": 1.4,
                    },
                },

                "sequence": {
                    "settling_frames": SETTLING_FRAMES,
                    "stationary_frames": STATIONARY_FRAMES,
                    "movement_frames": MOVEMENT_FRAMES,
                    "horizontal_displacement_m": (
                        horizontal_displacement
                    ),
                    "captures": records,
                },
            }

            report_path = output_dir / "pilot_report.json"

            report_path.write_text(
                json.dumps(report, indent=2, allow_nan=False),
                encoding="utf-8"
            )

            print("\nPilot output:", output_dir)
            print(
                "Horizontal displacement:",
                round(horizontal_displacement, 4),
                "metres"
            )

            self.assertGreater(
                horizontal_displacement,
                0.5,
                "Vehicle did not travel at least 0.5 metres "
                "horizontally. Controlled motion was not validated."
            )

            print("Horizontal vehicle movement check passed.")

        finally:

            for sensor in sensors:
                try:
                    sensor.stop()
                except Exception:
                    pass

            for actor in reversed(actors):
                try:
                    actor.destroy()
                except Exception:
                    pass

            world.apply_settings(original_settings)


if __name__ == "__main__":
    unittest.main(verbosity=2)
