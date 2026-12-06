# CARLA Optical-Flow Temporal Convention Diagnostic

## Objective

This standalone diagnostic experimentally compares CARLA 0.9.16 optical-flow
measurements with image displacement caused by a laterally translated,
textured planar target. It is designed to investigate:

- whether dimension-scaled flow resembles pixel displacement per capture or
  pixel displacement per second;
- whether the flow direction agrees with the previous-to-current or
  current-to-next image interval; and
- how the sensor behaves during startup, still frames, and the first motion
  frames.

The script does not assume a temporal unit or silently convert raw flow.
Comparisons and any classification are evidence from the experiment, not a
claim that either candidate convention is universally correct.

## Experimental setup

The script performs two separate synchronous configurations:

| Configuration | Fixed step | Sensor tick | Target speed |
| --- | ---: | ---: | ---: |
| A | 0.05 s | 0.0 s (every step) | configured physical speed |
| B | 0.1 s | 0.0 s (every step) | same configured physical speed |

Both cameras use `sensor_tick=0.0`, CARLA's documented per-step/default camera
mode. The synchronous world's fixed timestep therefore sets the capture cadence;
the sensors do not run a separate periodic timer at the same interval. This
avoids a potential capture-boundary scheduling interaction when sensor period
and fixed step are numerically equal. The previously observed single-frame gap
does not by itself prove that this interaction caused the omission.

Defaults are 1280 x 720, 90-degree horizontal FOV, a 20 m target distance, and
2 m/s lateral target speed. The default motion schedule records startup still
frames, positive lateral motion, a hold, reverse motion, and a final still
period. The target moves 0.1 m per capture in A and 0.2 m per capture in B;
physical speed remains 2 m/s in both.

The diagnostic spawns one Tesla Model 3 as a stationary camera rig, then a
target actor and co-located RGB and optical-flow sensors for each configuration.
Only actors spawned by the diagnostic are stopped or destroyed. The original
world settings and weather are restored in cleanup, including error and
interrupt paths.

## Mandatory visual preflight

Before the full motion schedule in **each** timestep configuration, the
diagnostic captures three still frames, moves the target by two per-timestep
increments at the configured physical speed, and records the RGB and raw flow
for every preflight frame. It checks camera-transform constancy, identifies
RGB pixels that changed inside the projected target search region, records the
changed-pixel bounding box and area, tracks RGB landmarks, and compares the
observed image displacement with both the commanded-motion projection and the
projection from measured actor transforms. A passing preflight resets the
target to its starting offset and records that reset before starting the main
schedule. A failed preflight is retained as `INVALID`; the full schedule is
skipped for that configuration and optical-flow units are not classified from
it.

### Synchronized callback collection

The collector advances each commanded schedule tick without blocking for a
sensor callback. It records the frame ID and timestamp actually returned by
`world.tick()`, then pairs RGB and optical-flow data only when both callback
measurements report that exact frame ID and matching timestamps. It does not
infer a sensor frame ID by incrementing a previous measurement and does not
substitute a neighboring frame.

CARLA 0.9.16's [sensor reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/#rgb-camera)
documents camera `sensor_tick` as the simulation-time interval between captures
and describes camera output per step unless that attribute changes the cadence.
The [synchronous-mode guide](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/#client-server-synchrony)
states that the server waits for a client tick before advancing in synchronous
mode. These documents specify capture cadence and world advancement, not when
the Python sensor callback is dispatched. If a scheduled frame is still missing after the
schedule has advanced, the collector makes at most two explicitly logged
callback-flush ticks while holding the final commanded target pose, with a
one-second total callback grace limit. These flush ticks are not substituted
for scheduled samples. If any scheduled measurement remains missing, is
duplicated, malformed, or cannot be archived, synchronization fails and the
configuration is reported `INCOMPLETE`; no optical-flow unit classification
is made. A timeout is a data-collection failure, not evidence about the
optical-flow convention.

Every callback is archived immediately under
`config_A\callback_raw\` or `config_B\callback_raw\`, including duplicate,
out-of-order, unscheduled, and late callbacks. Callback filenames contain a
per-sensor sequence number and the received frame ID, so duplicate frame IDs
do not overwrite one another. After raw archival, the in-memory callback event
contains only frame/timestamp, transform, image metadata, and the archive path;
it does not retain the CARLA measurement object or pixel payload.
Each sensor has a bounded pending callback queue, defaulting to 8 events.
Override the bound with `--max-pending-callback-events N` (a positive integer).
If a queue is full, the incoming callback's raw payload is still archived, an
overflow is recorded, and the configuration cannot complete or classify flow
units. Queue high-water marks and overflow counts are included in synchronization
diagnostics.

Before any configuration can be reported successful or analyzed for temporal
units, the recorder stops its sensors, waits up to one second for callbacks
already in progress and queued events to finish, and requires a 50 ms quiet
period. It then drains queued events and performs a final duplicate, overflow,
and callback/archive-error check. A duplicate for a scheduled frame or any
finalization error marks the configuration incomplete and prevents
classification. Callbacks observed during finalization are recorded. Any
callback arriving after recorder closure is also archived and causes the
subsequent integrity check to fail.

This is a bounded barrier, not an absolute guarantee that no callback can
arrive later: a callback dispatched after the final integrity check cannot be
known at classification time. Such late callbacks are still written to the
JSONL log/raw archive if the process remains alive, but the result already
reported cannot be retroactively revoked.

`sync_diagnostics.jsonl` records each callback and world tick, including
callback and measurement timestamps, tick number, returned world frame, queue
lengths, latest received RGB/flow frame, sensor alive state, target transform,
duplicate/out-of-order flags, and raw archive path. `sync_diagnostics.json`
summarizes expected, missing, duplicate,
out-of-order, and additional frame IDs, elapsed wait, latest world/callback
state, and sensor liveness. The JSONL event log remains the detailed record if
a callback arrives after the summary was written.

The default gates are:

| Gate | Default | Rationale |
| --- | ---: | --- |
| Target pose during still frames | matrix agreement within 1e-4 | Confirms the still period is actually stationary at transform precision. |
| Changed-region bounding-box area | at least 0.5% of the image | At 1280 x 720 this is 4,608 px, rejecting tiny or barely visible detections. |
| Source and tracked landmarks | at least 20 each | Provides a minimum sample for a robust median displacement rather than relying on a handful of corners. |
| Landmark tracking success | at least 60% | Requires a majority of source features to remain trackable inside the destination mask. |
| RGB displacement error | 35% relative or 1 px absolute | Allows pixel quantization and tracking error for the expected 6.4 px (A) or 12.8 px (B) two-tick motion while rejecting large disagreement. |
| RGB direction cosine | at least 0.8 | Rejects opposite or substantially misaligned observed movement. |
| Still frames / preflight motion | 3 / 2 ticks | Captures repeated still observations and a measurable multi-tick displacement while preserving the configured speed. |
| Steady motion samples | at least 4 per timestep and candidate interval | Keeps onset/reversal boundaries from being the only evidence for a unit hypothesis. |

These are explicit starting acceptance criteria, not universal sensor-quality
standards. They are stored in the diagnostic configuration and should not be
lowered silently. The preflight mask begins with the RGB-observed changed-region
bounding box clipped to the projected target face; it is warped to each frame
using the measured target plane geometry. Thus the optical-flow interior mask
is anchored by observed RGB change, not only by the assumed advertisement
bounding box. `preflight_visibility_overlay.png` shows the detected region for
review.

RGB differencing is not semantic segmentation: an independently moving
occluder inside the target search region could contribute changed pixels.
Inspect the saved overlay and raw preflight RGB before treating a passing
preflight as proof that the target asset itself is the sole source of motion.

The area, landmark, tracking-ratio, displacement-tolerance, direction-cosine,
and steady-sample gates can be adjusted explicitly with CLI options such as
`--minimum-target-bbox-area-fraction`, `--minimum-preflight-landmarks`,
`--minimum-landmark-tracking-success-ratio`,
`--rgb-displacement-relative-tolerance`,
`--rgb-displacement-absolute-tolerance-px`,
`--minimum-rgb-direction-cosine`, and
`--minimum-steady-motion-samples`. Values are recorded in
`metadata\diagnostic_config.json`.

### Geometry and target assumptions

The geometric reference uses CARLA camera-local coordinates (X forward, Y
right, Z up) and a pinhole projection. The horizontal FOV determines focal
length, with square pixels assumed. The principal-point convention is
configurable in `DiagnosticConfig`; the default uses `(W/2, H/2)`.

The default `static.prop.advertisement` blueprint is assumed to expose a
textured local Y-Z face, with its local +X side oriented toward the camera. Its
bounding box and observed transforms define the projected target polygon.
This model and the target's visible face must be checked in a live run; if the
blueprint or orientation differs, use an appropriate textured planar target
blueprint and update the configuration/geometry assumption before interpreting
results. The target is repositioned by known transforms before each world
tick. Renderer motion-vector behavior for this transform-based movement must
be verified experimentally.

## Requirements

- CARLA server and Python API version 0.9.16.
- CARLA map `Town10HD_Opt`.
- `numpy` and `opencv-python` in the Python environment.
- A clear location in which the rig and target can be spawned.
- Available blueprints: `vehicle.tesla.model3`,
  `static.prop.advertisement`, `sensor.camera.rgb`, and
  `sensor.camera.optical_flow`.

The module can be imported for offline analysis without importing CARLA or
connecting to a server. Collection only starts when the script is explicitly
run.

## Run

From the `carla-service` project directory, explicitly run:

```powershell
.\.venv\Scripts\python.exe research_dataset\diagnostics\optical_flow_temporal_convention\optical_flow_temporal_diagnostic.py
```

The script connects to `127.0.0.1:2000` by default, checks the client/server
versions and active map, and writes to a new timestamped directory below
`research_dataset\runs\optical_flow_temporal_convention\`. To choose another
new output directory:

```powershell
.\.venv\Scripts\python.exe research_dataset\diagnostics\optical_flow_temporal_convention\optical_flow_temporal_diagnostic.py --output-dir research_dataset\runs\optical_flow_temporal_convention\my_run
```

For the first supervised live check, run only the two timestep preflights and
stop before either full motion schedule:

```powershell
.\.venv\Scripts\python.exe research_dataset\diagnostics\optical_flow_temporal_convention\optical_flow_temporal_diagnostic.py --preflight-only
```

This mode reports `PREFLIGHT_COMPLETE` only if both configurations pass. Its
temporal-unit result intentionally remains `UNRESOLVED`; preflight-only output
is not a temporal-convention experiment.

An existing output directory containing files is not overwritten. The script
does not use or modify the v3B dataset directory.

## Output

Each run contains:

- `metadata\diagnostic_config.json`: requested settings, the two timesteps,
  movement distances, and explicit modeling choices.
- `metadata\experiment_report.json`: environment versions, map, per-configuration
  status (`COMPLETE`, `PREFLIGHT_COMPLETE`, `INVALID`, `INCOMPLETE`, or
  `FAILED`), errors, cleanup results, and temporal-basis assessment. Failed
  preflight configurations are marked `INVALID`; incomplete runs are not
  marked `COMPLETE`.
- `config_A\sync_diagnostics.jsonl` and `config_B\sync_diagnostics.jsonl`:
  append-only callback and world-tick diagnostics. The corresponding
  `sync_diagnostics.json` summarizes the latest capture batch and reports
  missing, duplicate, reordered, and additional IDs.
- `config_A\` and `config_B\`:
  - `preflight\preflight_report.json`: pass/fail checks, measured area,
    landmark counts and success ratio, commanded/geometric/RGB displacement,
    and all still, motion, and reset frame metadata.
  - `preflight\preflight_visibility_overlay.png`: detected RGB changed-region
    bounding box over the moved RGB frame.
  - `preflight\verified_visible_mask.npy` and
    `preflight\verified_reference_polygon.npy`: derived mask and its reference
    geometry used to create frame-specific optical-flow masks.
  - `callback_raw\rgb\*.bgra` and `callback_raw\flow\*.f32`:
    byte-preserved data for every received callback, including frames that
    could not be paired.
  - `preflight\rgb\`: decoded RGB previews for exact synchronized preflight
    pairs.
  - `rgb_raw\*.bgra`: legacy location is no longer used for newly collected
    runs; manifests point to unique callback archive paths.
  - `rgb\*.png`: decoded RGB sensor images for visual inspection and tracking.
  - `optical_flow_raw\*.f32`: legacy location is no longer used for newly
    collected runs; manifests point to unique callback archive paths.
  - `frames.jsonl` and `frames.csv`: frame IDs, timestamps, phases, target and
    both camera transforms, raw filenames, and byte counts.
  - `analysis\analysis.json` and `analysis\comparisons.csv`: per-frame
    interior-target statistics, geometric and RGB landmark references,
    previous-to-current/current-to-next comparisons, and startup observations.

The flow payload is decoded as little-endian float32 pairs `(x, y)` with shape
`[height, width, 2]`, without normalization or temporal conversion. Values are
preserved before decoding. The analysis reports the comparison after scaling
the raw X component by image width and Y by image height, but names the result
as unassigned units until evidence supports a temporal interpretation.

## Interpreting results

The report compares two magnitude hypotheses independently:

1. dimension-scaled raw flow corresponds to pixel displacement over one
   capture interval; or
2. dimension-scaled raw flow corresponds to pixel displacement per second.

Both hypotheses are checked across both fixed timesteps. Direction cosines are
reported separately for candidate previous-to-current and current-to-next
intervals. A temporal-unit label is left unresolved if evidence is missing or
neither or both hypotheses fit the configured tolerance. Direction agreement
does not by itself establish the temporal unit, and a magnitude match does not
by itself establish vector direction or the correct interval.

Unit classification is gated on successful preflight, enough steady-motion
samples, sufficient RGB landmark counts and tracking ratios, and RGB
displacement that agrees in magnitude and direction with both commanded and
measured-geometry predictions. The classifier compares magnitude evidence
against RGB displacement for both adjacent-frame interval candidates; flow
vector direction is reported separately and is not folded into the unit label.
If these requirements fail or the candidate intervals imply contradictory
unit labels, the result remains `UNRESOLVED`.

First-measurement and first-motion statistics are retained separately; the
diagnostic does not drop a presumed initialization frame. The first sensor
measurement is tagged with its CARLA frame and timestamp but that tag alone
does not prove which rendered frames CARLA's velocity buffer compares.

## Limitations and live-validation requirements

- This is a controlled comparison, not guaranteed ground truth. Lucas-Kanade
  landmark tracking, projected actor geometry, and CARLA's flow field each have
  different error sources.
- A visible static-prop plane and its bounding-box orientation are assumptions
  until verified on the live map.
- The image-difference-derived visible region is an approximation, not semantic
  instance segmentation. Occluders or animated background content within the
  projected target region can contaminate it; review the saved RGB and overlay.
- The target's exact rendered motion and optical-flow history behavior must be
  checked in CARLA 0.9.16; transform updates might not behave like continuous
  physical motion in the renderer's velocity pass.
- The script tests adjacent-frame candidate intervals but cannot infer an
  undocumented shader time basis from frame IDs alone.
- The diagnostic uses a single synchronous client as the world tick owner.
  Do not run it alongside another client that also ticks or changes world
  settings.
- A successful offline unit-test run only validates utility behavior. It does
  not validate CARLA's live optical-flow convention or guarantee that the
  target can spawn at a particular map location.
