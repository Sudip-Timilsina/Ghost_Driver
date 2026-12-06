# GhostDriver Optical Flow Pilot v3B

## Objective

Pilot v3B records a stationary 100-frame RGB, depth, and CARLA optical-flow
baseline. It checks whether synchronized sensors report near-zero motion while
the ego vehicle is held stationary. This is a sensor baseline, not a geometric
accuracy experiment and not evidence that CARLA optical flow is validated.

The collector does not spawn traffic or pedestrians. It only owns and cleans
up the Tesla Model 3 and the three cameras it successfully spawns.

## Configuration

The required experiment configuration is fixed:

- CARLA client/server version: 0.9.16
- Host and port: `127.0.0.1:2000`
- Map: `Town10HD_Opt`
- Vehicle: `vehicle.tesla.model3`, role name `ghostdriver_v3b`
- Synchronous simulation with `fixed_delta_seconds=0.05`
- 20 FPS, 1280 × 720, horizontal FOV 90 degrees
- RGB, depth, and optical-flow cameras use the same rigid mount and 0.05 s tick
- Exactly 100 synchronized sensor frames

The vehicle is held with zero throttle/steering, brake, and hand brake. Capture
waits until its measured speed stays under the configurable threshold for the
requested number of consecutive world frames. If it moves during capture, the
run is marked failed or incomplete. Cameras are spawned and subscribed only
after this warm-up, preventing large image buffers from accumulating while the
vehicle settles.

The collector preserves the active compatible physics substepping settings.
If substepping is enabled but cannot cover the required 0.05 s world step, it
raises `max_substeps` only as much as needed. Original world settings and
weather restoration is attempted in `finally`. Actor shutdown, destruction,
settings restoration, and weather restoration are attempted independently; a
failed cleanup operation is recorded and prevents `COMPLETE`.

## Installation requirements

Use the project `.venv` with the CARLA 0.9.16 Python API, NumPy, and OpenCV
installed. This repository's requirements already pin these packages. The
collector imports CARLA only when explicitly executed; unit tests do not need a
running CARLA server.

## Run manually

From `carla-service` in PowerShell:

```powershell
& .\.venv\Scripts\python.exe research_dataset\tools\optical_flow_pilot_v3b.py
```

Optional controls include `--stationary-speed-threshold-mps`,
`--stationary-consecutive-frames`, `--stationary-timeout-seconds`,
`--sensor-timeout-seconds`, `--max-sensor-lag-frames`, `--flow-thresholds`,
`--host`, `--port`, and `--output-dir`.

The program is not run at import time. Running the command above explicitly
starts collection and connects to the configured CARLA server. The default
destination refuses to overwrite an existing file; use a new `--output-dir`
for a subsequent run.

## Output structure

```text
research_dataset/runs/optical_flow_pilot_v3b/
  rgb/                 frame_XXXXXXXX.png
  depth/               frame_XXXXXXXX.npy (raw BGRA uint8, lossless)
  optical_flow/        frame_XXXXXXXX.npy (raw float32 [height, width, 2])
  metadata/
    experiment_config.json
    environment.json
    frames.json
    manifest.csv
  reports/
    experiment_report.json
    baseline_metrics.json
    baseline_metrics.csv
    visualizations/
      flow_XXXXXXXX.png
      rgb_difference_XXXXXXXX.png
      depth_difference_XXXXXXXX.png
```

Manifest entries are written only after the RGB/depth/flow tuple has passed
frame, timestamp, shape, raw-byte, and camera-transform checks. Frame metadata
and metric CSV data are flushed as frames are accepted so partial runs retain
diagnostic information. The experiment report starts as `INCOMPLETE`; the final
persisted report is `COMPLETE` only after exactly 100 contiguous valid frames,
successful cleanup, and successful persistence of final metadata and summary
outputs.
Unexpected or duplicate queued frame IDs fail the run rather than being
silently discarded. A process termination that bypasses Python cleanup leaves
the report's fail-closed `INCOMPLETE` status in place.

## Optical-flow encoding

CARLA 0.9.16 documents the raw optical-flow buffer as two 32-bit floats per
pixel, x then y, with components in `[-2, 2]`. The 0.9.16
[`OpticalFlowCamera.cpp`](https://github.com/carla-simulator/carla/blob/0.9.16/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/OpticalFlowCamera.cpp)
enables a 16-bit render target, reads each pixel's `FFloat16Color` R/G values,
maps each with `(channel - 0.5) * 4`, then appends x followed by y to a float
array. The
[`OpticalFlowImage` type](https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/sensor/data/Image.h)
and
[`OpticalFlowImageSerializer`](https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/sensor/s11n/OpticalFlowImageSerializer.h)
confirm this is a distinct float-pair image, not BGRA bytes. On the supported
x86 CARLA environment, the collector decodes that contiguous data as
little-endian float32 with shape `[height, width, 2]` and saves the values
unchanged. It does not apply additional normalization.

CARLA documentation describes projected pixel velocity and says image-size
scaling converts components to pixel units, but neither the sensor source nor
the documentation establishes a time basis such as per-frame or per-second.
The C++ conversion does not use `DeltaSeconds`. The report therefore labels
measurements as raw components and does not convert them into pixels per
frame or pixels per second.

Depth is saved as its original BGRA uint8 channels in a lossless NumPy array.
CARLA's
[0.9.16 depth reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/#depth-camera)
defines packed depth as `R + 256*G + 65536*B`, normalized by `256^3 - 1`,
then multiplied by 1000 meters. Since raw bytes are BGRA, the v3 geometry
decoder reads B/G/R from byte indices 0/1/2 and applies that formula; alpha is
not part of depth. The collector passes the untouched raw buffer to that
decoder for diagnostic frame differences and separately saves all four
original channels. It does not choose axial versus radial interpretation.

RGB is written as PNG from CARLA's BGRA image data. PNG is lossless; raw alpha
is retained in the image.

## Validation criteria

The collector requires:

- CARLA client and server both report 0.9.16, and the active map is
  `Town10HD_Opt`.
- All required vehicle/camera blueprints are available.
- The vehicle meets the stationary speed criterion before capture and remains
  under it during capture.
- RGB, depth, and optical flow each report the same frame ID and timestamps
  within the configured tolerance.
- Sensor timestamps advance by the fixed 0.05 s interval within tolerance.
- World snapshot frame/time matches the sensor record.
- Sensor dimensions, raw byte counts, optical-flow finiteness/range, and
  co-located transforms are checked.
- Exactly 100 accepted frames are written for `COMPLETE`.

Near-zero flow is measured and reported, not used as a claim of sensor
correctness. RGB and decoded-depth frame-to-frame mean absolute differences
are diagnostic measures, not acceptance proof.

## Known limitations

- GPU camera callbacks may arrive several world ticks after image rendering;
  frames are collected by their measurement IDs rather than callback arrival.
- Same-frame IDs and timestamps establish which simulation frame each sensor
  measurement describes; they do not establish the optical-flow algorithm's
  forward/backward interval convention or time basis.
- Vehicle speed below threshold does not rule out tiny pose jitter, renderer
  noise, or static-scene animation.
- Depth has no axial/radial interpretation selected here.
- Flow metric thresholds are configurable diagnostics and are not validation
  thresholds for CARLA's correctness.
- Diagnostic flow color maps use a per-image magnitude display scale; raw
  measurement arrays remain unchanged and are the source for numerical metrics.
- Lighting/post-processing and image compression behavior can affect RGB/depth
  difference measures. CARLA world weather and settings are saved and restored.
- Synchronous collection assumes this collector is the only CARLA client issuing
  world ticks during the run.
- The report is authoritative for run completion. A status of `COMPLETE`
  requires cleanup and output persistence; `RUNNING` execution state with
  `INCOMPLETE` status after an abrupt process termination is not a successful
  dataset.
- `baseline_metrics.json` contains aggregate measurements but is not a
  completion marker; use `reports/experiment_report.json`'s `status` as the
  authoritative run result.

## CARLA 0.9.16 references

- [Optical-flow camera and raw-data reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/#optical-flow-camera)
- [Depth camera encoding reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/#depth-camera)
- [Sensor data and callbacks](https://carla.readthedocs.io/en/0.9.16/core_sensors/)
- [Synchrony and fixed timestep](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)
