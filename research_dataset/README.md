# GhostDriver Research Dataset Preparation

## Status and scope

This document is the single planning reference for the future multi-map
research dataset. It records the collection contract and readiness gates; it
does not implement a collection recorder or executable collection profiles,
or authorize a live collection.

The objectives are to support RAFT fine-tuning, RAFT/Farneback comparison,
speed-aware motion and visual prediction, latency evaluation, and challenging
driving conditions. The dataset must retain unmodified sensor output and
enough metadata to audit every derived sample.

## Existing work audit

| Area | Existing work | Status for the full dataset |
| --- | --- | --- |
| Sensor pilot | [Optical Flow Pilot v3B](tools/README_optical_flow_pilot_v3b.md) specifies a 100-frame stationary RGB, depth, and optical-flow baseline at 20 FPS on Town10HD_Opt, with per-frame measured speed, transforms, frame IDs, timestamps, and raw modality paths. | Useful collector design only; no completed v3B output was found. It has no semantic-segmentation stream, scenario matrix, multi-map collection, or release-level split policy. |
| Pilot v2 analysis | The existing offline report checks 70 consecutive RGB/flow captures, byte counts, timestamps, and raw-flow range. | Its overall status is `INCONCLUSIVE`; the comparison did not validate CARLA flow direction or temporal units. |
| Geometry and sensor decoding | The v3 geometry utilities and tests cover optical-flow and depth decoding helpers. | Decoder tests do not establish optical-flow temporal meaning or make CARLA flow validated ground truth. |
| Temporal diagnostic | The standalone temporal-convention diagnostic and its README define a controlled comparison and exact frame synchronization. | The [2026-12-01 09:09 report](runs/optical_flow_temporal_convention/optical_flow_temporal_20261201T090952Z/metadata/experiment_report.json) is `INVALID` for both configurations: visible target area was 0.00146 of the image against a 0.005 threshold, only 6 source landmarks were found against a 20-landmark minimum, and no landmarks tracked. Its temporal-basis result is `UNRESOLVED`. The run is evidence of an invalid preflight, not a flow-unit result. |
| Dataset scenarios | No executable scenario profile was found. | The matrix below is the planning contract; map route suitability, scenario assets, and scripts remain pending evaluation/implementation. |
| Dataset metadata | Pilot-specific frame metadata exists in the v3B collector. | The shared v1 JSON Schema and offline validator are implemented in `schemas/dataset_schema_v1.json` and `tools/dataset_metadata.py`; no dataset recorder is implemented. |
| Dataset splits | No train/validation/test split manifest was found. | An offline, seeded, session-level 70/15/15 manifest generator is implemented. The release seed and an actual manifest remain pending real, complete session metadata. |

Existing pilot collectors and experiment outputs remain unchanged. A
successful pilot or a valid sensor synchronization result alone is not a
dataset-quality or optical-flow-ground-truth validation.

## Provisional research decisions

- The synchronization protocol below is proposed and has not been
  experimentally validated.
- CARLA 0.9.16; target collection frequency 20 Hz and proposed
  `fixed_delta_seconds=0.05` (20 simulation steps per second); sensor capture
  scheduling must be verified separately.
  Synchronous simulation is preferred for controlled collection.
- Configure the proposed fixed timestep explicitly at collection startup and
  verify the effective world settings and observed frame/timestamp cadence.
- Treat 20 Hz as a target, not a verified sensor schedule. Configure and record
  each sensor's effective `sensor_tick` and verify its actual measurement
  frame IDs.
- Multiple CARLA maps selected from the verified available inventory below;
  review route, intersection, and scenario coverage before collection.
- Comprehensive scenario coverage is a target, not a claim that scenarios
  have already been implemented or tested.
- Co-located RGB, optical-flow, depth, and semantic-segmentation cameras.
- Record physical vehicle state and measured speed at every accepted frame;
  commanded speed is separate metadata.
- Partition by complete session into train, validation, and test, initially
  70/15/15; adjacent frames and all derived samples from one session stay in
  the same partition.
- Evaluate network latency at requested 200 ms, 500 ms, and 800 ms through
  controlled replay or an independent network-impairment layer. Vehicle speed
  and network latency are independent experimental dimensions.
- Do not use CARLA optical flow as training ground truth until its temporal
  interval, direction, scaling, and alignment pass the validation gates below.

## Verified CARLA environment inventory

The following inventory was reported for the CARLA 0.9.16 client/server
environment. It records availability and the current world snapshot only; it
does not establish scenario coverage, map suitability, or successful sensor
operation.

### Versions, current map, and available maps

| Item | Verified value |
| --- | --- |
| CARLA client version | `0.9.16` |
| CARLA server version | `0.9.16` |
| Current map | `Carla/Maps/Town10HD_Opt` |
| Vehicle blueprints | 41 |
| Pedestrian blueprints | 52: `walker.pedestrian.0001` through `walker.pedestrian.0052` |

Available maps (13):

- `AnnotationColorLandscape`
- `Town01`, `Town01_Opt`
- `Town02`, `Town02_Opt`
- `Town03`, `Town03_Opt`
- `Town04`, `Town04_Opt`
- `Town05`, `Town05_Opt`
- `Town10HD`, `Town10HD_Opt`

This is an availability list only. It does not mean each map has been loaded,
evaluated for route diversity, or judged suitable for the research scenarios.
No map shortlist is finalized; any shortlist proposed before route review is
provisional.

The vehicle inventory count does not establish that a bicycle-related vehicle
blueprint has cyclist AI behavior. Cyclist assets, control behavior, and
scenario validity remain to be verified independently.

### Available sensor blueprints

The environment inventory reports 19 distinct sensor blueprints:

- Cameras (8): `sensor.camera.rgb`, `sensor.camera.depth`,
  `sensor.camera.semantic_segmentation`,
  `sensor.camera.instance_segmentation`, `sensor.camera.optical_flow`,
  `sensor.camera.dvs`, `sensor.camera.normals`,
  `sensor.camera.cosmos_visualization`.
- Other sensors (9): `sensor.other.collision`, `sensor.other.gnss`,
  `sensor.other.imu`, `sensor.other.lane_invasion`,
  `sensor.other.obstacle`, `sensor.other.radar`, `sensor.other.rss`,
  `sensor.other.v2x`, `sensor.other.v2x_custom`.
- LiDAR (2): `sensor.lidar.ray_cast`,
  `sensor.lidar.ray_cast_semantic`.

Radar is included in the nine `sensor.other.*` entries. Blueprint availability
does not establish synchronization, data quality, suitability for a research
role, or validated behavior. The planned RAFT inputs and unresolved optical
flow status remain as specified below.

### Observed current weather snapshot

These are the observed current/default weather values for
`Town10HD_Opt`—one snapshot, not a complete weather test plan:

| CARLA weather parameter | Observed value |
| --- | ---: |
| `cloudiness` | 20.0 |
| `precipitation` | 0.0 |
| `precipitation_deposits` | 0.0 |
| `wind_intensity` | 10.0 |
| `sun_azimuth_angle` | 300.0 |
| `sun_altitude_angle` | 45.0 |
| `fog_density` | 2.0 |
| `fog_distance` | 0.75 |
| `fog_falloff` | 0.1 |
| `wetness` | 0.0 |
| `scattering_intensity` | 1.0 |
| `mie_scattering_scale` | 0.03 |
| `rayleigh_scattering_scale` | 0.0331 |
| `dust_storm` | 0.0 |

These values do not demonstrate that rain, storms, fog, wet roads, or dust
scenarios have been implemented or tested. Those remain planned conditions
requiring controlled profiles and validation.

## Map × Scenario Feasibility Matrix

The map list below is verified for availability only. No map has been approved
for collection. Potential roles are hypotheses, not findings about map layout,
route diversity, or sensor quality. A map's `_Opt` suffix does not imply that
it is better suited to this research than its similarly named counterpart.

### Map feasibility

| Map name | Driving-data candidate? | Potential research value (hypothesis only) | Still needs verification | Current status |
| --- | --- | --- | --- | --- |
| `AnnotationColorLandscape` | Undetermined; assess separately before considering normal driving data. | Unknown until its content and intended use are inspected. | Whether it contains usable roads, routes, spawn points, and sensor-ready scenes. | Available — not evaluated |
| `Town01` | Potential candidate; not approved. | Could contribute a distinct town-map sample; actual layout and diversity are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town01_Opt` | Potential candidate; not approved. | Could be compared with `Town01`; differences and research value are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town02` | Potential candidate; not approved. | Could contribute a distinct town-map sample; actual layout and diversity are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town02_Opt` | Potential candidate; not approved. | Could be compared with `Town02`; differences and research value are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town03` | Potential candidate; not approved. | Could contribute a distinct town-map sample; actual layout and diversity are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town03_Opt` | Potential candidate; not approved. | Could be compared with `Town03`; differences and research value are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town04` | Potential candidate; not approved. | Could contribute a distinct town-map sample; actual layout and diversity are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town04_Opt` | Potential candidate; not approved. | Could be compared with `Town04`; differences and research value are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town05` | Potential candidate; not approved. | Could contribute a distinct town-map sample; actual layout and diversity are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town05_Opt` | Potential candidate; not approved. | Could be compared with `Town05`; differences and research value are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town10HD` | Potential candidate; not approved. | Could contribute a distinct town-map sample; actual layout and diversity are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |
| `Town10HD_Opt` | Potential candidate; not approved; this is the reported current map. | Could be compared with `Town10HD`; differences and research value are unknown. | Route/spawn coverage, road features, scenario suitability, and sensor QA. | Available — not evaluated |

No map shortlist is finalized. If an initial shortlist is needed for planning,
it must remain provisional until routes, spawn points, scenario coverage, and
sensor quality have been evaluated.

### Scenario feasibility

Categories describe likely feasibility, not implementation status:

- **A — Native CARLA capability:** a relevant simulator capability or weather
  parameter is available in principle; version-specific behavior and scenario
  quality still require verification.
- **B — Scriptable:** likely achievable with CARLA APIs, the reported vehicle
  and pedestrian inventories, or a separately controlled replay/data layer.
  This does not mean the script or scenario exists.
- **C — Custom assets, external simulation, or additional investigation:**
  confirmed assets or behavior are insufficient, or the scenario exceeds
  verified native capability.

| Scenario group | Scenario | Category | Likely approach and required assets/sensors | Limitations and validation needed |
| --- | --- | --- | --- | --- |
| Normal driving | Straight roads | A | Select road segments from an evaluated map; RGB, with depth/semantic segmentation as needed. | No routes or map geometry have been evaluated yet. |
| Normal driving | Curves, sharp turns, and turning | A | Use verified road geometry and route definitions; RGB, optional depth/IMU. | Curve radii, turn variety, route continuity, and spawn points are unknown. |
| Normal driving | Intersections | A | Use map intersections with scripted routes; RGB and optional semantic segmentation. | Intersection layouts and traffic-control coverage need map-by-map review. |
| Normal driving | Highway and high-speed segments | A | Identify suitable long routes before applying a scripted speed profile; vehicles, RGB, vehicle-state metadata. | No map is established as highway-like; road suitability and safe speeds need evaluation. |
| Normal driving | Lane changes and overtaking | B | Script vehicle control and route transitions; vehicles, RGB, optional semantic segmentation/radar. | Lane markings, safe gaps, controller behavior, and repeatability need testing. |
| Normal driving | Braking and acceleration | B | Script throttle/brake profiles; vehicle control/state and RGB; record measured speed. | Verify actual dynamics and retain commanded and measured speed separately. |
| Normal driving | Stationary vehicle and stop-and-go traffic | B | Hold or script ego control and traffic actors; vehicles, RGB, optional collision sensor. | Verify stationary drift, queue behavior, seeds, and reproducibility. |
| Normal driving | Emergency braking and sudden obstacles | B | Script braking onset and obstacle appearance/trajectory; vehicles or verified obstacle assets, RGB, optional depth/collision. | Trigger timing, actor safety, asset availability, and repeatability need validation. |
| Traffic and dynamic actors | Dense and sparse traffic | B | Script actor counts/trajectories or use verified Traffic Manager behavior; vehicle assets, RGB, optional semantic segmentation/radar. | Exact actor roles/blueprints, density limits, and deterministic behavior need verification. |
| Traffic and dynamic actors | Pedestrian crossings | B | Script crossing paths with available pedestrian blueprints and a verified controller; RGB, optional depth/semantic/instance segmentation. | Blueprint availability is verified; controller, crossing paths, and safety/repeatability are not. |
| Traffic and dynamic actors | Moving obstacles | B | Script vehicle or pedestrian trajectories; RGB, optional depth/semantic segmentation/radar. | Define obstacle actor, trigger, trajectory, and event timing; validate repeatability. |
| Traffic and dynamic actors | Static obstacles and parked vehicles | B | Use vehicle actors for parked vehicles; verify static-prop assets before using them; RGB, optional depth/semantic segmentation. | Prop availability is not established by the reported vehicle/pedestrian inventory. |
| Traffic and dynamic actors | Emergency vehicles | C | Investigate exact vehicle blueprints and supported emergency-light/siren behavior; otherwise use a versioned custom asset/script. | The count of 41 vehicle blueprints does not identify emergency vehicles or validate their behavior. |
| Traffic and dynamic actors | Cyclist interactions | C | Verify a cyclist actor/controller or provide a versioned custom asset and motion script; RGB, optional depth/semantic segmentation. | Bicycle-related vehicle blueprints alone do not establish cyclist AI or realistic cycling behavior. |
| Weather and visibility | Clear weather | A | Configure and record a clear-weather profile; RGB, optional depth. | The recorded current-weather snapshot is not a tested clear-weather profile. |
| Weather and visibility | Rain, heavy rain, and storm-like parameter combinations | A | Configure precipitation, deposits, wind, and other recorded weather parameters; RGB, optional depth. | A weather setting is not evidence that appearance, storm behavior, or driving effects have been validated; no dynamic thunder/lightning is assumed. |
| Weather and visibility | Wet roads | A | Configure wetness; RGB and, if physical behavior matters, vehicle-state/traction measurements. | Visual wetness does not establish water depth, friction, or changed vehicle dynamics. |
| Weather and visibility | Fog | A | Configure fog parameters; RGB, optional depth. | Verify rendered visibility, distances, and reproducibility; current snapshot values do not demonstrate a fog trial. |
| Weather and visibility | Cloudy conditions | A | Configure cloudiness and record actual weather settings; RGB. | Verify the rendered effect across selected maps and lighting conditions. |
| Weather and visibility | Different lighting and sun positions (day, night, dawn, dusk) | A | Configure sun position/time-of-day and record map lighting; RGB. | Night lighting and map-specific lights require visual QA and repeatability checks. |
| Weather and visibility | Dust storm or severe dust visibility | A, with additional effect validation | The reported weather snapshot includes `dust_storm`; configure and record it; RGB. | The snapshot does not prove a severe or reproducible visibility effect. Validate before treating it as covered. |
| Road and environmental hazards | Debris and blocked roads | C | Verify usable static props or create versioned assets; script placement/routes; RGB, optional depth/semantic/collision. | Static-prop inventory and suitable debris assets are not established. |
| Road and environmental hazards | Flooded roads and standing water | C | Inspect maps for existing water; otherwise use custom assets or external simulation; RGB, optional depth. | Dynamic water depth/flow and vehicle interaction are not established native capabilities here. |
| Road and environmental hazards | Landslide and rockfall | C | Use versioned debris/terrain assets and scripted triggers, or external simulation; RGB, optional depth/collision. | CARLA availability inventory does not establish geological-failure simulation or rockfall assets. |
| Road and environmental hazards | Uneven or damaged road surfaces | C | Investigate map geometry/material/friction controls; use custom road assets if needed; RGB, depth, vehicle state. | Surface inventory and physical effects are unverified; visual texture alone is not a validated road-dynamics change. |
| Road and environmental hazards | Construction zones | C | Verify signage/barriers/worker assets or create versioned assets and scripts; RGB, optional semantic segmentation. | The reported inventory does not establish construction-zone asset availability. |
| Road and environmental hazards | Roadside obstacles | C | Verify static prop assets or create versioned assets; script placement; RGB, optional depth/semantic/collision. | Do not assume props are present based only on vehicle, pedestrian, and sensor counts. |
| Sensor and communication degradation | Camera blackout or interruption | B | Script sensor stop/restart or mask/drop the stream in a controlled replay; RGB stream and event metadata. | Preserve raw data and distinguish intentional interruption from capture failure. |
| Sensor and communication degradation | Noisy or degraded sensor observations | B | Apply a versioned noise, blur, occlusion, or other observation transform; preserve pristine RGB and transform parameters. | Do not describe a derived degradation as native sensor noise without evidence. |
| Sensor and communication degradation | Missing sensor frames | B | Inject deliberate frame drops in replay or record actual capture loss; sensor frame IDs/timestamps and diagnostics. | Preserve every received frame and label intentional drops separately from unexplained loss. |
| Sensor and communication degradation | Delayed remote video | B | Use controlled replay or an external video/network impairment layer; RGB, timestamps, latency logs. | Validate delay measurement and keep the original capture timeline unchanged. |
| Sensor and communication degradation | Network latency conditions | B | Evaluate through controlled replay/impairment at the planned 200/500/800 ms conditions; record measured latency and source session. | Latency must remain independent of vehicle speed; validate injection point and measured delay. |
| Sensor and communication degradation | Packet loss and jitter | C | Use an external network-impairment tool or replay layer; record loss, jitter, seed, and policy. | Tooling, measurement, and reproducibility remain to be selected and validated. |

The category is a feasibility assessment only; none of these scenarios is
claimed implemented or tested. Map- and scenario-specific verification is
required before collection. Coverage reports must show requested and observed
counts by map, scenario family/variant, weather, road surface, measured-speed
band, modality, and split. A scenario counts as covered only when its event and
quality gates are observed, not merely because it was planned or labelled.

## Speed coverage and measurement

The following are provisional initial research categories, not validated
CARLA vehicle limits or mandatory target speeds. Calculate the speed-band
label from measured speed, never from the commanded target. The inclusive
upper boundary convention below gives every nonnegative measured speed exactly
one band:

| Band | Measured speed |
| --- | ---: |
| Stationary | `0 <= speed <= 1` km/h |
| Low | `1 < speed <= 20` km/h |
| Medium | `20 < speed <= 50` km/h |
| High | `50 < speed <= 80` km/h |
| Very high | `speed > 80` km/h |

Thus exact boundary values 1, 20, 50, and 80 km/h belong to Stationary, Low,
Medium, and High respectively; zero belongs to Stationary. Store the measured
speed continuously in m/s and store the velocity vector separately. Derive
km/h and the band label from the measured value. The stationary band is a
provisional speed category, not proof the vehicle was physically motionless;
a separate tolerance may be needed to distinguish small physical or numerical
motion from stationary behavior. That tolerance is unresolved and must not be
invented or presented as validated.

For each simulation frame, measure the CARLA vehicle velocity vector and
compute its three-dimensional magnitude:

`speed_mps = sqrt(vx*vx + vy*vy + vz*vz)`

Associate vehicle state with that frame's world snapshot, using the snapshot's
simulation frame ID and timestamp—not sensor callback arrival time. Record
vehicle transform, velocity vector, measured speed, vehicle control inputs,
and commanded target speed when applicable. Retain acceleration and angular
velocity when available as frame-linked supplementary measurements; the
current v1 vehicle-state schema does not yet define fields for them, so adding
first-class fields requires a versioned schema update.

Store `speed_mps`, derived `speed_kmh`, the original velocity vector, vehicle
pose, and (when applicable) signed longitudinal speed in the vehicle frame.
Store commanded/target speed separately; never substitute it for measurement.
Retain the simulation frame ID and simulation timestamp for every vehicle
state measurement. Report actual measured values even when a frame does not
meet the eventual stationary tolerance. Reverse direction is retained in the
signed longitudinal value; speed magnitude stays nonnegative.

### Provisional speed-control strategy

Use controlled target-speed profiles to make comparable experiments
repeatable, while recording actual measured speed throughout each session.
Record acceleration, braking, and speed transitions where available, and
report commanded-versus-measured deviations. Record collisions, traffic
interference, route constraints, hazards, control limits, and other known
reasons a target was not reached. Different maps, traffic density, road
geometry, and hazards may prevent reaching a commanded speed.

Do not discard a session solely because measured speed did not follow its
target. Preserve the data, describe the deviation, and label session and
sample validity according to the required integrity checks and the intended
analysis.

## Proposed collection-session protocol

A collection session is a traceable, independently identifiable recording
unit with a unique `session_id`. The following lifecycle is provisional and
has not been exercised as a full dataset collection:

1. **Session configuration and preflight:** freeze and record configuration,
   planned map/route/scenario, vehicle, weather, sensor settings and schedules,
   target-speed profile, timestep, and applicable random seeds.
2. **Controlled scenario initialization:** establish the planned actors,
   vehicle state, route, and environment; record actual initialized values.
3. **Data capture:** capture measurements against simulation frame IDs and
   timestamps, and record vehicle state throughout the session.
4. **Event and sensor-health monitoring:** retain collisions, interventions,
   traffic interference, sensor failures, missing measurements, and other
   events with their frame/time references.
5. **Session termination:** record the reason for stopping and end simulation
   time/frame, including early stops.
6. **Integrity and completeness checks:** validate required frames,
   timestamps, payloads, synchronization, metadata, and failure records.
   Mark the session incomplete when required data or integrity checks fail;
   preserve records for audit instead of deleting them.
7. **Manifest generation and split assignment:** generate manifests from
   validated records and assign whole sessions to the existing session-level
   split policy.

The session record should identify the CARLA version; map and route; vehicle
blueprint and configuration; scenario identifiers; weather; sensor
configuration and capture schedules; target-speed profile; measured-speed
distribution; simulation timestep; start/end simulation timestamps and frame
IDs; random seeds; collection software/configuration version; completion and
validity status; and event/failure records.

The current v1 schema represents `session_id`, CARLA versions, map name,
scenario/environment, sensor inventory, world settings, seed fields, assets,
coverage labels, and session status/reasons. Route identity is currently
nested in scenario metadata; vehicle blueprint/configuration is represented
in frame-level vehicle state rather than a complete session-level vehicle
configuration. The schema does not currently define session start/end
simulation timestamps or frame IDs, target-speed profile, measured-speed
distribution summary, collection software/configuration version, or a
session-level event/failure log. Record these in linked, auditable metadata
until a versioned schema revision adds appropriate fields. Do not imply that
the current schema already supports them.

### Scenario and speed coverage plan

Organize collection as a purposeful coverage plan rather than a full Cartesian
product of every scenario and speed band:

- **Core baseline sessions:** normal driving across selected speed bands and
  selected, evaluated maps/routes.
- **Scenario-specific sessions:** traffic, weather, visibility, and road-hazard
  conditions chosen to measure their particular effects.
- **Targeted interaction sessions:** selected combinations that answer a
  specific research question, such as a vehicle maneuver under traffic or
  reduced visibility.

Not every scenario must be collected at every speed. Prioritize meaningful
combinations, predefine requested coverage, and report untested or
underrepresented combinations instead of implying they were covered.
Physical speed describes vehicle motion; network latency describes
communication delay. Never infer one from the other. Store latency trials as
separate, traceable variants linked to their source sessions, retaining the
original source timestamps and split assignment.

### Repetitions and sample adequacy

Repeated sessions help distinguish repeatable effects from random variation.
Vary random seeds where appropriate and record route, scenario, vehicle,
weather, sensor configuration, speed profile, and seed so repetitions can be
compared. Do not assert a statistically sufficient number of repetitions or
sessions without a power or coverage analysis. The metadata validator's
minimum of three complete sessions is a software requirement to populate its
three splits, not evidence that three sessions are scientifically sufficient.

### Session validity and quality reporting

Report per-session actual speed distribution and simulation time spent in each
measured-speed band, commanded-versus-measured speed deviations, and relevant
acceleration/braking transitions. Keep missing-data intervals separate from
observed time in a band. Also report completion status and failure reasons,
collisions and interventions, missing sensor measurements, scenario and route
coverage, and repetition/random-seed coverage.

Technical session completeness is distinct from suitability for a particular
analysis. A session can pass required capture and integrity checks while being
unsuitable for a specific question—for example, if it lacks a needed speed
band, scenario event, sensor modality, or validated flow label. Report
analysis-specific inclusion/exclusion criteria and coverage shortfalls without
rewriting the source session's capture history.

## RAFT sample and optical-flow contract

### Canonical learning sample

An intended forward-flow learning sample uses:

- RGB image `I_t` at source frame ID `f_t` and simulation timestamp `t`;
- RGB image `I_t+1` at the immediately following captured simulation frame ID
  `f_t+1` and timestamp `t+1`;
- one flow field whose source pixels and endpoints correspond to exactly the
  same interval from `I_t` to `I_t+1`;
- the frame IDs, timestamps, sensor IDs, calibration, and transforms for all
  three records.

The logical RGB pair record must contain:

- `pair_id`, `session_id`, `source_frame_id`, and `target_frame_id`;
- `source_timestamp_s`, `target_timestamp_s`, and `time_interval_s`;
- `source_RGB_reference` and `target_RGB_reference`;
- `image_width_px` and `image_height_px`;
- a `camera_calibration_reference` and source/target camera-transform
  references;
- `pair_validity_status` (`valid`, `invalid`, or `unresolved`) and reasons
  for any invalidity.

The current v1 JSON schema names the interval `delta_t_s`, RGB references
`source_rgb_ref`/`target_rgb_ref`, and status `pair_status`. Image dimensions
and calibration are available through the referenced sensor inventory; the
referenced frame measurements provide per-frame camera transforms. Resolve
these links for both source and target. This README protocol does not alter the
schema.

For a standard consecutive-frame pair, require
`target_frame_id == source_frame_id + 1`; the expected timestamp interval is
0.05 seconds at the proposed 20 Hz target. Confirm the actual timestamps
against the configured timing tolerance once that tolerance is decided.
Missing or skipped simulation frames break the pair: do not call the remaining
images consecutive and do not interpolate or synthesize missing RGB.

Do not infer the flow interval from a filename, callback order, or a presumed
“current frame” convention. Store the flow measurement's own CARLA frame ID
and timestamp plus explicit `interval_start_frame_id` and
`interval_end_frame_id`. Those interval fields may be `unresolved` until
validated. Do not emit a RAFT ground-truth sample from an unresolved mapping.
In particular, a flow measurement reported at frame N is not automatically
the label for RGB frames N and N+1. Retain its raw payload and metadata and
leave its pair association `unresolved` or `unvalidated` until independent
temporal and geometric evidence supports the match.

### Flow direction, coordinates, units, and validity

The canonical RAFT target, after validation and any documented conversion, is
forward displacement in pixel coordinates: `u` increases to the right, `v`
increases downward, and a vector at `(u, v)` in `I_t` points to its
correspondence in `I_t+1`. The expected unit is pixels per frame interval.
These are the dataset's target semantics, **not an assertion that CARLA's raw
flow already has those semantics**.

Preserve CARLA's raw optical-flow bytes unchanged and record the decoder
version, channel order, array shape/dtype, and documented component range.
The optical-flow sensor's temporal convention, direction/sign, units, and
exact frame association remain unresolved. Until independent controlled
evidence establishes the temporal interval, vector direction/sign, spatial
alignment, and scale:

- mark `flow_label_status` as `unverified` or `unresolved`;
- mark the flow-to-pair association, `flow_timebase`, `flow_direction`,
  `flow_units`, and scale/alignment interpretation as unresolved;
- do not convert the raw values or call them ground truth;
- keep Farneback as a comparison estimate, not a reference label.

Only create a converted training target after a versioned validation record
supports every conversion. Record the validated temporal direction and frame
interval, coordinate convention, scale, and invalid-pixel policy only after
evidence exists. Store both the raw source and derived label, with the
conversion code/version and validation reference. Represent invalid,
occluded, out-of-frame, or non-finite pixels with an explicit validity mask
and reason codes. Never silently replace invalid values with zero.

### Calibration and transforms

For every camera stream, record image dimensions, horizontal FOV, intrinsic
matrix, distortion settings, sensor blueprint and attributes, sensor-to-vehicle
extrinsics, and vehicle-to-world transform for each frame (or an explicitly
referenced, immutable calibration record if unchanged). Record coordinate
conventions and units. Semantic-segmentation palette/class mapping and depth
encoding/decoder version are part of the modality metadata.

## Sensor inventory and research relevance

The base target is 20 Hz (one sample per 0.05 s world step) for selected
camera modalities. This does not make every modality an input to RAFT or mean
all sensors must run simultaneously. Event sensors are event-driven; IMU/GNSS,
LiDAR, radar, and other supplementary rates and their alignment policy must be
selected before use.

### Proposed collection timing and synchronization (not validated)

This protocol is a collection requirement, not evidence that CARLA 0.9.16
currently emits the intended schedule. At startup, explicitly set the
proposed synchronous world mode and `fixed_delta_seconds=0.05`, then record
and verify the effective settings. Verify each sensor's configured
`sensor_tick` (or explicitly record that it is not applicable) and its actual
capture schedule from CARLA measurement frame IDs and timestamps. Do not infer
capture timing from callback frequency.

Simulation time and wall-clock time are separate:

- Use the world snapshot's frame ID and elapsed simulation timestamp as the
  reference for each simulation step.
- For each sensor measurement, retain its reported CARLA simulation frame ID
  and simulation timestamp as the primary synchronization evidence. Also
  record `session_id`, `sensor_id`, sensor measurement timestamp, transform
  when available, wall-clock callback arrival timestamp, capture status, and
  validity.
- Callback arrival time is diagnostic wall-clock metadata only. It is not
  sensor capture time and must never replace a CARLA measurement timestamp.
- The common identity is the session plus its simulation frame ID. Do not
  associate data by nearest timestamp or callback order; compare timestamps
  against the world snapshot as a consistency check using a tolerance that
  must be selected before collection.

The current v1 record model carries session/frame identity on the parent frame
and sensor ID, measurement frame/timestamp, transform, and status on each
measurement. Callback-arrival wall-clock time is not currently a dedicated v1
field. Preserve it in linked synchronization diagnostics until a versioned
schema revision formally represents it; this documentation does not change the
JSON schema.

Configure selected RGB, depth, optical-flow, and other sensors for compatible
capture schedules, but verify the schedule from actual CARLA frame IDs. Match
measurements by simulation frame identity. A late measurement remains
associated with its reported frame; never assign it to the next frame because
it arrived late. Preserve and report missing, duplicate, late, unexpected,
and out-of-order callbacks. Callback arrival order may differ from simulation
capture order; archive all payloads and analyze by recorded simulation frame
ID.

The implementation must use bounded callback waits and bounded queues, with
explicit failure reporting if a bound is reached. Timeout and queue-cap
values are unresolved; do not infer or claim validated values. Preserve
incomplete/invalid measurements and their diagnostics rather than silently
discarding or substituting them. A sensor restart or frame-counter
discontinuity must be recorded and treated as a synchronization boundary
until its behavior is explicitly handled.

| Sensor | Purpose | Expected frequency and synchronization | Research role |
| --- | --- | --- | --- |
| RGB camera | Image observations; consecutive `I_t`, `I_t+1` frames are the RAFT input. | 20 Hz target; exact frame ID and timestamp against the world snapshot and paired modalities. | **RAFT input.** |
| Optical-flow camera | Candidate dense motion label and CARLA/Farneback comparison. | 20 Hz target; record exact frame/timestamp; independently validate which RGB interval it represents. | Candidate optical-flow supervision only; still **unverified as ground truth**. |
| Depth camera | Geometry, occlusion, distance, and scene-analysis support. | 20 Hz target; exact frame/timestamp pairing with RGB where enabled. | Supplementary geometry validation; not a default RAFT input. |
| Semantic-segmentation camera | Class masks for road, actors, and scene stratification. | 20 Hz target; exact frame/timestamp pairing with RGB where enabled; record palette and conversion. | Supplementary supervision/analysis; not a default RAFT input. |
| Instance-segmentation camera | Instance-level masks and actor separation where semantic classes are insufficient. | Optional 20 Hz when used; exact frame/timestamp pairing. | Supplementary, not essential to current RAFT objective. |
| IMU | Ego acceleration, angular motion, and inertial context. | Optional configured `sensor_tick`; retain native measurement frame/timestamp. Join to camera samples only by documented frame/time tolerance; do not silently interpolate. | Supplementary GhostDriver motion research; not a RAFT input. |
| GNSS | Global position/georeferencing where the map and research question need it. | Optional configured `sensor_tick`; record native timestamp/frame and coordinate reference. Join by explicit time policy. | Supplementary; not a RAFT input. |
| LiDAR | Optional 3D geometry/context for a specific scene or obstacle study. | Scenario-dependent; configure rate and retain native timestamps/transforms. | Supplementary; use only where justified, not a RAFT input. |
| Radar | Optional range/radial-motion context for dynamic traffic studies. | Scenario-dependent; retain native frame/timestamp and calibration. | Supplementary; use only where justified, not a RAFT input. |
| Collision events | Mark collisions and event timing. | Event-driven, not periodic; retain event frame/timestamp and actor references. | Supplementary safety/scenario outcome label. |
| Lane-invasion events | Mark lane-boundary crossing events. | Event-driven, not periodic; retain event frame/timestamp and marking metadata. | Supplementary driving-behavior label. |
| Other available sensors (DVS, normals, Cosmos visualization, obstacle, RSS, V2X, and V2X custom) | Add only for an explicitly scoped research question. | Their rate, representation, synchronization/join, and failure policy must be specified before use. | Supplementary and optional; availability does not make them required dataset inputs. |

RGB is the required temporal anchor. An event or lower-rate sensor is never
duplicated across frames as if it were a new measurement. If a derived
frame-aligned value is needed, preserve the native event/sample and record the
join/interpolation method and validity separately.

Depth is supplementary geometry-validation data: synchronize it by simulation
frame identity, retain its native frame/timestamp and transform, and do not
treat it as a RAFT input by default. For every other selected sensor, retain
its own simulation frame ID, measurement timestamp, and transform/calibration
metadata where available. IMU, GNSS, LiDAR, radar, semantic segmentation,
instance segmentation, and event sensors may have different sampling
schedules; do not assume 20 Hz or simultaneous operation. Define and validate
sensor-specific synchronization requirements before using a measurement in a
training target.

## Offline metadata validation (V1 and V2 Stage 1)

The immutable V1 schema is
[dataset_schema_v1.json](schemas/dataset_schema_v1.json). The separate V2
schema is [dataset_schema_v2.json](schemas/dataset_schema_v2.json). Both use
JSON Schema Draft 2020-12. The reusable validator and V1 split generator are
in [dataset_metadata.py](tools/dataset_metadata.py).

V1 records keep `schema_version: "1.0"` on sessions. The existing
`validate_record(record_type, record)` and `validate_dataset(dataset)` APIs,
their V1 schema path, and their V1 behavior remain unchanged. V1 datasets
without a dataset manifest continue through the V1 validator.

V2 datasets use a root `dataset_manifest` with `schema_version: "2.0"` and
release metadata. The V2 root requires arrays for sessions, frames, RGB pairs,
flow labels, latency experiments, sensor schedules, callback observations,
flow-validation records, session events, session finalizations, research
assessments, and latency-delivery observations. Every V2 session declares
`schema_version: "2.0"`.

The explicit dispatcher is `validate_dataset_versioned(dataset)`. It routes a
V2 dataset only when the manifest declares `"2.0"`; a dataset without a
manifest follows the legacy V1 path unless V2-only collection names or a
misplaced root version declaration make it ambiguous. Unsupported manifest
versions are rejected. `validate_record_v2` and `validate_dataset_v2` provide
separate V2 structural-validation entry points. No V1 record is automatically
migrated or upgraded.

**V2 Stage 1 implements structural validation only:** record shapes,
required fields, types, enums, formats, conditional field requirements, root
manifest version, and required collection-array types. It does not yet resolve
references or establish cross-record integrity. In Stage 1, callback
ordering and schedule adherence were not implemented; Stage 2A adds the
schedule/callback checks below. Session-finalization revision chains are
implemented in Stage 2B; flow-evidence integrity is implemented in Stage 2C.
Latency measurement references and split-integrity checks are implemented in
Stage 2D. Automatic latency split assignment, payload hash checks,
vehicle-speed/vector consistency, and research suitability remain outside the
validator.

**V2 Stage 2A adds schedule and callback cross-record validation:** schedules
must resolve to sessions and session sensor inventories, epoch ranges and
overlap are checked, callback references are resolved to the correct schedule,
epoch, session, and sensor, and callback status/arrival ordering evidence is
checked. Missing observations are validated only for explicit, selected,
enabled periodic slots; event-driven and unevaluable policies do not create
synthetic missing observations. No cross-record callback rule invents timing
deadlines or rounds sensor ticks to world-frame intervals. Epoch overlap is
checked across schedule records for the same session and sensor, duplicate
schedule/epoch/observation IDs are rejected, and callbacks require resolved
epochs unless they are explicitly classified as unexpected and therefore
unassociated. Duplicate ordering uses matching arrival clock and sequence
metadata rather than collection-array position. Exact-frame identity and
timestamp consistency remain separate; timestamp differences are not assumed
from frame identity, and timestamp checks use only existing declared tolerance
metadata.

**V2 Stage 2B adds session-finalization cross-record validation:** every
finalization resolves to its session, finalization IDs are unique, revisions
form a consecutive supersession chain from revision 1, and only the terminal
authoritative record determines the session's current technical status. Running
sessions cannot carry finalizations, and finalized session statuses must match
the authoritative finalization. Check statuses remain unmodified; a
`not_assessed` check is not treated as passed. Finalization validation does
not add scientific thresholds or new required checks.

**V2 Stage 2C adds optical-flow evidence integrity:** validation records must
resolve to their flow label and RGB pair, agree on session and frame interval,
and match declared direction, coordinate convention, units, and scale status.
A flow label marked `validated` must reference a passed validation record that
satisfies its approval requirements. Passed validations require resolvable
geometric or independent evidence references to a frame or measurement payload
in the same session; Farneback comparison evidence alone is insufficient.
Pending, failed, rejected, and not-assessed records are not promoted to passed.
This validates metadata linkage and evidence provenance, not scientific
thresholds or CARLA optical flow as ground truth.

**V2 Stage 2D adds latency and split integrity:** latency experiments and
delivery observations must resolve to existing sessions and frame/RGB-pair
samples in the same session. Completed latency records require a measured
non-negative millisecond value, while undelivered observations cannot claim a
completed delivery latency. Completed latency variants with a declared source
split must agree with it. Session assignments use only `train`, `validation`,
or `test`; `validate_split_manifest` checks the existing complete-session
manifest output against session IDs, assignments, and realized split counts.
The V2 root schema does not embed a split-manifest field, so this manifest
check is called separately. These checks do not add latency thresholds or
automatically assign inherited splits.

**V2 Stage 2E adds vehicle-state and research-assessment integrity:** embedded
vehicle states are checked against their containing frame/session identity,
session frame bounds, duplicate frame identities, declared coordinate/unit
consistency, and the existing measured-speed relationship. Assessment session
and included/excluded evidence references must resolve within that session;
assessment IDs are unique, and a `suitable` result requires resolvable included
evidence from frames marked valid. Other assessment states are preserved and
are not promoted to `suitable`. This checks linkage and declared metadata only:
it does not infer research suitability or add physical thresholds. The current
assessment schema defines no approval fields or typed criteria-evidence
structure, so no additional approval policy is inferred.

**V2 Stage 2F adds `validate_final_dataset_v2`:** it runs the full V2 schema and
Stage 2A–2E integrity checks, and validates the separate split manifest when
one is supplied. Its report includes an overall `valid`/`invalid` metadata
result, failed collection categories, the original path-qualified issues,
observed record statuses, and categories that remain unassessed. A `valid`
result means these metadata checks passed; it does not assert research
suitability or readiness. The individual stage entry points remain available.

The offline [V3B-to-V2 adapter](tools/v3b_to_v2_adapter.py) reads the documented
V3B output layout and writes a V2 dataset plus a separate adapter report to a
new, caller-selected directory. It preserves frame IDs and timestamps, records
available sensor inventory, file hashes, RGB frame pairs, raw-flow labels, and
partial vehicle state. V3B does not contain V2 callback-arrival observations,
flow interval/independent-reference evidence, full vehicle-state vectors,
latency records, splits, or research assessments; these are left absent or
unresolved and listed in the report. The adapter marks its generated session
incomplete and never infers a successful finalization from a V3B `COMPLETE`
report. Its V2 validation output may therefore contain issues for unsupported
required fields rather than treating missing evidence as valid.

Run it offline from `carla-service`, choosing an output directory outside the
source run:

```powershell
.\.venv\Scripts\python.exe -m research_dataset.tools.v3b_to_v2_adapter `
  --input-dir <v3b-run-directory> `
  --output-dir <new-adapter-output-directory>
```

The V1 validator reports schema and cross-record issues without mutating
records. It checks finite numeric values, measured-speed consistency, stable
frame keys, duplicate identifiers, sensor-inventory references, exact
sensor/world frame and timestamp synchronization, frame cadence, RGB-pair
references/order, and flow-label references. Flow direction, interval,
timebase, scale, and spatial alignment remain unresolved unless separately
supported by validation evidence.

The splitter accepts complete session records only. It validates each session,
assigns each `session_id` once, defaults to the documented 70/15/15 ratios,
records the seed and realized counts, and reports scenario/speed coverage
shortfalls. At least three complete, valid sessions are needed to populate all
three partitions. It does not fabricate inputs or create a manifest until
real session metadata is supplied. The `jsonschema` dependency is already
pinned in the project requirements; no additional dependency is needed.

From the `carla-service` directory, run the split generator against an existing
JSONL file of complete session records (choose a new output path):

```powershell
.\.venv\Scripts\python.exe -m research_dataset.tools.dataset_metadata `
  --sessions-jsonl <path-to-real-sessions.jsonl> `
  --output <new-splits.json> `
  --seed <integer>
```

The V1 validation APIs are `validate_record(record_type, record)` and
`validate_dataset(dataset)`. V2 structural validation is available through
`validate_record_v2`, `validate_dataset_v2`, and
`validate_dataset_versioned`. Focused offline tests are in
`research_dataset/tests/test_dataset_metadata.py`.

## Proposed metadata schema

The following tables explain the implemented v1 record contract; `required`
means the key is present in every applicable
record (a `null` value is allowed only where the listed type includes `null`).
`optional` means the key may be omitted with the stated reason. Types use JSON
terms (`string`, `integer`, `number`, `boolean`, `array`, `object`) with
constraints stated in the field description. All timestamps are finite
simulation seconds unless named `_utc`, which is RFC 3339 UTC text. All paths
are dataset-root-relative POSIX paths. Do not encode missing required
measurements as plausible defaults.

### Dataset session record (`session_manifest`)

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `schema_version` | string | Required | Proposed literal `1.0`. |
| `dataset_release` | string | Required | Immutable release identifier. |
| `session_id` | string | Required | Globally unique UUID; split isolation key. |
| `sequence_ids` | array[string] | Required | One or more unique sequence IDs owned by this session. |
| `started_at_utc` | string | Required | RFC 3339 UTC. |
| `ended_at_utc` | string or null | Required | RFC 3339 UTC; null until finalized. |
| `status` | string | Required | `running`, `complete`, `incomplete`, `failed`, or `invalid`. |
| `status_reasons` | array[string] | Required | Empty only when complete; explicit failure/invalidation reasons otherwise. |
| `carla_client_version` | string | Required | Exact reported version. |
| `carla_server_version` | string | Required | Exact reported version. |
| `map_name` | string | Required | Exact CARLA map name, not a guessed category. |
| `world_settings` | object | Required | Includes synchronous mode, `fixed_delta_seconds` (s), substepping settings, and capture rate (Hz). |
| `scenario_environment` | object | Required | Schema below; actual as-run settings, not only requested settings. |
| `sensor_inventory` | array[object] | Required | Sensor metadata records below. |
| `traffic_manager` | object or null | Required | Settings and deterministic seed/configuration, or null if unused. |
| `scenario_seed` | integer or null | Required | Seed used by scripts/TM; null only if no stochastic component. |
| `split` | string or null | Required | `train`, `validation`, `test`, or null before release split assignment. |
| `asset_and_script_versions` | array[object] | Required | IDs, versions, and SHA-256 for custom assets/scripts; empty if none. |
| `coverage_labels` | object | Required | Planned labels and separately observed labels/counts. |

### Individual simulation frame record (`frame_manifest`)

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `frame_key` | string | Required | Stable key `${session_id}/${sequence_id}/${frame_id}`. |
| `session_id` | string | Required | Foreign key to session. |
| `sequence_id` | string | Required | Unique within session; never spans sessions. |
| `frame_id` | integer | Required | CARLA world snapshot frame ID. |
| `timestamp_s` | number | Required | CARLA simulation elapsed seconds; finite and strictly increasing within sequence. |
| `world_snapshot` | object | Required | Snapshot frame ID and timestamp, both checked against `frame_id`/`timestamp_s`. |
| `vehicle_state` | object | Required | Vehicle state schema below. |
| `scenario_environment` | object | Required | As-run scenario phase/event and environment reference or immutable snapshot. |
| `sensor_measurements` | object[string, object] | Required | Sensor-name keyed measurements; each present modality has an exact record below. |
| `quality_status` | string | Required | `valid`, `invalid`, or `incomplete`. |
| `quality_issues` | array[string] | Required | Empty only if valid; enumerated or descriptive reasons. |

### Consecutive RGB frame-pair record (`rgb_pair_manifest`)

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `pair_id` | string | Required | Unique stable pair key. |
| `session_id` | string | Required | Both frames must belong to this session. |
| `sequence_id` | string | Required | Both frames must belong to this sequence. |
| `source_frame_id` | integer | Required | `f_t`. |
| `target_frame_id` | integer | Required | `f_{t+1}`; must be the immediately following expected captured world frame. |
| `source_timestamp_s` | number | Required | Timestamp for `I_t`. |
| `target_timestamp_s` | number | Required | Timestamp for `I_t+1`; must be greater than source. |
| `delta_t_s` | number | Required | `target_timestamp_s - source_timestamp_s`; expected 0.05 s for the 20 FPS target. |
| `source_rgb_ref` | string | Required | Frame key/modality reference for `I_t`. |
| `target_rgb_ref` | string | Required | Frame key/modality reference for `I_t+1`. |
| `flow_label_ref` | string or null | Required | Reference to flow label proposed for this interval; null when absent/unresolved. |
| `pair_status` | string | Required | `valid`, `invalid`, or `unresolved`. |
| `pair_issues` | array[string] | Required | Missing, duplicate, corrupt, nonconsecutive, or synchronization reasons. |

### Optical-flow label record (`flow_label_manifest`)

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `flow_id` | string | Required | Unique label/measurement ID. |
| `session_id` | string | Required | Foreign key to session. |
| `sequence_id` | string | Required | Foreign key to sequence. |
| `measurement_frame_id` | integer | Required | CARLA frame ID reported by flow measurement. |
| `measurement_timestamp_s` | number | Required | CARLA measurement timestamp. |
| `interval_start_frame_id` | integer or null | Required | Null while interval convention is unresolved. |
| `interval_end_frame_id` | integer or null | Required | Null while interval convention is unresolved. |
| `flow_label_status` | string | Required | `unverified`, `unresolved`, `validated`, or `invalid`. |
| `flow_direction` | string | Required | Initially `unresolved`; validated convention must state source-to-target direction. |
| `coordinate_convention` | string | Required | Initially `unresolved`; canonical derived target is pixel `(u,v)`, `u` rightward and `v` downward. |
| `flow_units` | string | Required | Initially `unresolved`; canonical derived target is pixels per source-target frame interval. |
| `flow_timebase` | string | Required | Initially `unresolved`; name exact interval/time basis only after validation. |
| `raw_data_ref` | string | Required | Immutable raw CARLA payload path. |
| `raw_dtype` | string | Required | Exact raw decode dtype (proposed `<f4` after validation of encoding). |
| `raw_shape` | array[integer] or null | Required | Record `[height, width, 2]` only when verified for the measurement; otherwise null with an unresolved status. |
| `raw_channel_order` | array[string] or null | Required | Record `["x", "y"]` only as documented/verified; otherwise null. No inferred pixel-unit conversion. |
| `derived_data_ref` | string or null | Required | Null until a validated, versioned conversion is authorized. |
| `validity_mask_ref` | string or null | Required | Mask identifying usable pixels; null only if not generated, never means all-valid by implication. |
| `invalid_pixel_policy` | string | Required | Explicit mask plus reason codes; no silent zero fill. |
| `validation_record_ref` | string or null | Required | Evidence for direction, interval, scale, and alignment; null while unvalidated. |

### Sensor metadata and per-frame measurement

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `sensor_id` | string | Required | Stable unique sensor identity within session. |
| `sensor_type` | string | Required | Controlled name: `rgb`, `optical_flow`, `depth`, `semantic_segmentation`, `instance_segmentation`, `imu`, `gnss`, `collision`, `lane_invasion`, or approved extension. |
| `blueprint_id` | string | Required | Exact CARLA blueprint ID or explicit external processor ID. |
| `attributes` | object | Required | All effective sensor/processor settings, including `sensor_tick`. |
| `expected_frequency_hz` | number or null | Required | 20 Hz for baseline cameras; event-driven sensors use null. |
| `width` / `height` | integer or null | Required | Pixels for image sensors; null for non-image sensors. |
| `fov_horizontal_deg` | number or null | Required | Degrees for cameras, otherwise null. |
| `intrinsics` | array[array[number]] or null | Required | 3x3 camera matrix or null for non-camera sensors. |
| `distortion` | object or null | Required | Effective lens/distortion parameters. |
| `sensor_to_vehicle_transform` | object | Required | Translation in m and rotation in degrees, in declared CARLA coordinates. |
| `calibration_id` | string or null | Required | Immutable calibration reference; null only if not calibrated/applicable, with reason. |
| `measurement_frame_id` | integer or null | Required | CARLA frame for this measurement; null only for events lacking a CARLA frame. |
| `measurement_timestamp_s` | number | Required | Simulation elapsed seconds. |
| `raw_path` | string or null | Required | Dataset-relative immutable bytes path; null only when no payload exists for event data. |
| `encoding` | string | Required | Explicit bytes/array encoding and channel order. |
| `shape` | array[integer] or null | Required | Actual decoded payload shape where applicable. |
| `dtype` | string or null | Required | Exact stored/decoded dtype. |
| `byte_count` | integer or null | Required | Raw payload byte length. |
| `sha256` | string or null | Required | Lowercase SHA-256 of exact raw file bytes. |
| `sync_status` | string | Required | `exact`, `event`, `unaligned`, or `failed`, with documented join policy. |

### Vehicle state

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `actor_id` | integer | Required | CARLA actor ID. |
| `blueprint_id` | string | Required | Exact vehicle blueprint. |
| `world_transform` | object | Required | Position in m and orientation in degrees, CARLA world frame. |
| `velocity_world_mps` | object `{x,y,z}` | Required | Measured CARLA velocity vector in m/s. |
| `measured_speed_mps` | number | Required | Nonnegative 3D magnitude of measured velocity, m/s. |
| `measured_speed_kmh` | number | Required | Derived measured speed, km/h. |
| `signed_longitudinal_speed_mps` | number or null | Optional | Vehicle-forward signed component, m/s; null if not computed. |
| `commanded_speed_mps` | number or null | Optional | Controller target in m/s; never substitutes for measured speed. |
| `control_command` | object or null | Optional | Actual requested throttle/brake/steer/handbrake or controller command. |
| `control_source` | string or null | Optional | `manual`, named controller, `traffic_manager`, or other identified source. |

### Scenario and environment

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `scenario_family` | string | Required | Controlled category from the scenario matrix. |
| `scenario_variant` | string | Required | Versioned named scenario variant. |
| `scenario_phase` | string | Required | Current scripted phase, e.g. approach, turn, braking, recovery. |
| `event_labels` | array[string] | Required | Observed event labels; empty if none. |
| `route_id` | string or null | Required | Verified map route reference, null only if route is not applicable. |
| `map_name` | string | Required | Exact installed CARLA map name. |
| `road_surface` | string | Required | Observed/configured category and provenance; use `unknown` rather than infer. |
| `weather_parameters` | object | Required | Effective CARLA weather values, including sun, precipitation, fog, wetness, wind, and deposits. |
| `lighting_profile` | string or null | Required | Named/versioned profile or null if not separately controlled. |
| `actor_states` | array[object] | Required | Relevant actor IDs, roles, blueprints, transforms, and scripted state. |
| `scenario_seed` | integer or null | Required | Actual used seed, null only if deterministic without a seed. |
| `custom_assets` | array[object] | Required | Asset/script IDs, versions, and hashes; empty if none. |

### Network-latency experiment

| Field | Type | Requirement | Units / allowed values |
| --- | --- | --- | --- |
| `latency_experiment_id` | string | Required | Unique replay/impairment trial ID. |
| `source_session_id` | string | Required | Source capture session; all copies retain its split assignment. |
| `replay_id` | string | Required | Unique replay instance. |
| `requested_latency_ms` | number | Required | 200, 500, or 800 ms in the initial experiment plan. |
| `measured_latency_ms` | number | Required | Measured end-to-end delay; never fill with requested value as a proxy. |
| `latency_direction` | string | Required | Explicitly identify affected direction/path. |
| `injection_point` | string | Required | Named client/server/network boundary. |
| `jitter_ms` | number or null | Required | Measured or configured jitter; null if not measured, with reason. |
| `packet_loss_fraction` | number or null | Required | Fraction in `[0,1]`, null if not measured/injected. |
| `reordering_policy` | string | Required | Explicit policy, including `none` where applicable. |
| `replay_seed` | integer or null | Required | Seed for impairment/replay randomness. |
| `vehicle_speed_source_session_ref` | string | Required | Reference to unchanged physical-speed measurements; latency must not alter this annotation. |
| `result_status` | string | Required | `complete`, `incomplete`, `failed`, or `invalid`. |

## Dataset manifests and splitting

The future release publishes these four manifests:

1. `dataset_manifest.json`: schema/release versions, modality inventory,
   immutable session/sequence/sample counts, and manifest checksums.
2. `sessions.jsonl`: one proposed dataset-session record per `session_id`,
   including status and observed coverage.
3. `frames.jsonl`, `rgb_pairs.jsonl`, and `flow_labels.jsonl`: records using
   the schemas above, linked by stable IDs and exact frame references.
4. `splits.json`: one `session_id` assignment, split algorithm/version, target
   proportions, pending/final seed, realized counts, and audit results.

Keep the existing initial session-level target of **70% train, 15% validation,
15% test**. Sessions are indivisible and scenario-aware assignment may cause
realized proportions to differ. The split seed remains pending. Freeze the
split manifest per release; no adjacent frames, pairs, sequences, crops, or
latency replays from one source session may cross splits.

Record the seed and split configuration so assignment is reproducible. Keep
every frame and pair from a session together, and assign derived latency
variants to the same split as their source session. Review repeated or
near-identical sessions for temporal/route leakage; where they are strongly
related, keep them together or document the leakage assessment. Report map,
scenario, measured-speed-band, and weather coverage in each split, including
missing and underrepresented combinations.

The current split generator balances/reports the scenario-family,
scenario-variant, and measured-speed-band labels supplied in session metadata;
map/weather coverage and near-identical-session leakage need a separate
release-level audit. The generator does not establish scientific adequacy or
automatically detect similar runs.

## Dataset integrity and acceptance rules

1. **Identifiers and ordering:** `session_id` is the permanent split/isolation
   key; `sequence_id` is unique within it; `frame_key` is the stable frame key.
   Frame IDs and timestamps must increase in capture order. An RGB pair is
   ordered source `I_t` then target `I_t+1`, and must reference consecutive
   expected captured world frames in one sequence.
2. **Flow direction and coordinates:** the intended derived target is forward
   source-to-target displacement from `I_t` to `I_t+1`; pixel `(u,v)` has `u`
   rightward and `v` downward. CARLA flow measurement frame does not itself
   identify this interval. Until validation, interval, direction, timebase,
   scale, and alignment are explicitly `unresolved`; do not publish CARLA raw
   flow as verified RAFT ground truth.
3. **Units and invalid pixels:** intended derived labels use pixels per
   `I_t`-to-`I_t+1` interval, but CARLA raw units remain unresolved. Store raw
   bytes unchanged. Invalid/occluded/out-of-bounds pixels use an explicit
   boolean validity mask and reason codes; never silently replace them with
   zero.
4. **Synchronization:** match by CARLA simulation frame identity; use world
   snapshots as the reference frame ID and elapsed simulation timestamp.
   Compare sensor measurement timestamps to the snapshot within a configured
   tolerance, but never synchronize by nearest timestamp. Event and lower-rate
   sensors retain native measurements; any temporal join is separately
   identified and validated.
5. **Callback order and lateness:** callback arrival order may differ from
   capture order. Preserve every callback with its simulation frame ID,
   simulation timestamp, sensor ID, callback-arrival time, and status; analyze
   in simulation-frame order. Late or unexpected measurements retain their
   reported frame identity and must not be assigned to a neighboring frame.
6. **Missing/skipped frames:** record the missing frame and reason when known.
   A skipped frame breaks a consecutive RGB pair. Do not substitute or
   interpolate neighboring images. Mark affected pairs invalid or unresolved
   and sessions incomplete as required by the collection contract.
7. **Duplicates and out-of-order data:** detect duplicate measurements by
   session, sensor, and simulation frame ID. Preserve and report every
   duplicate payload; do not silently select one, even if checksums match.
   Record out-of-order callbacks and retain their original frame IDs.
8. **Invalid measurements and timestamps:** use the schema's explicit
   measurement statuses (`captured`, `missing`, `invalid`) and synchronization
   statuses (`exact`, `event`, `unaligned`, `failed`). Record inconsistent
   timestamps, invalid sensor data, and rejected-pair reasons; mark affected
   measurements/pairs invalid or unresolved as appropriate, never relabel
   them as valid.
9. **Bounded waiting and queues:** implementation must use bounded callback
   waits and bounded queues. The timeout and queue capacity are unresolved;
   do not invent or claim validated values. A timeout, overflow, or unresolved
   callback at finalization must be reported and prevent an affected pair or
   session from being marked complete. Preserve received payloads and
   diagnostics.
10. **Corruption and incomplete sessions:** preserve exact source bytes and
   record byte-count, decoder, finite-value, checksum, transform, and
   calibration failures. Do not silently repair, interpolate, or rewrite raw
   input. Incomplete sessions require an explicit non-complete status and
   reasons; retain rejected records for audit.
11. **Coverage:** report requested and observed counts by verified map, scenario
   family/variant, weather, surface, measured-speed band, modality, and split.
   Planned labels do not count as observed events.

## Latency study

Evaluate 200 ms, 500 ms, and 800 ms conditions by controlled replay or an
independent impairment/replay layer. Record requested and measured latency,
direction, injection point, jitter, loss/reordering if present, and replay
seed in separate latency-experiment metadata. Original captured data keeps
its original simulation timestamps and measurement frame IDs. Delayed or
replayed frames retain references to their original source frames and
collection session; record delivery/delay timing separately and never
overwrite source capture timestamps with delayed delivery timestamps. Do not
change vehicle speed to simulate latency and do not mix latency-conditioned
copies across train/validation/test if they share a source session.
The current v1 latency record identifies a source session but does not define a
per-frame source-reference list; retain that provenance in a linked replay
manifest until it is added through a versioned schema update.

## Readiness gates before the testing phase

The full recorder is not implemented. Before a small supervised test collection
is authorized:

1. Evaluate route diversity and research suitability across the verified map
   inventory; select multiple maps and document route coverage. Verify required
   actor/sensor behavior for the selected scenarios.
2. Resolve the temporal diagnostic's target-visibility failure. The latest
   preflight found too little visible area and too few trackable landmarks;
   do not relax those gates merely to pass.
3. Independently validate optical-flow frame interval, direction, scale, and
   spatial alignment at the intended 0.05 s cadence. Keep the status unresolved
   unless all criteria pass.
4. Freeze and validate the metadata schema, calibration process, scenario
   definitions/assets, speed controller, and split algorithm/seed.
5. Validate all four modalities together for synchronization, completeness,
   decoding, raw preservation, actor/world cleanup, and incomplete-run
   reporting in a short pilot.
6. Validate the replay latency pipeline separately from physical driving and
   ensure all source-session variants share one split.
7. Review coverage and integrity reports before scaling collection. Do not
   begin large-scale collection or RAFT label generation before these gates.

## Unresolved decisions

- Which available maps offer sufficiently different road layouts for the
  research objectives?
- Which routes and spawn points should be selected on each chosen map?
- Which hazards can be built with verified existing assets, and which need
  custom assets or external simulation?
- Are cyclist interactions realistically supported by available assets and
  validated actor-control behavior?
- Which weather effects can be reproduced reliably, including visibility and
  any claimed physical road effects?
- What final measured-speed band thresholds should be used, and what
  stationary-speed tolerance is appropriate?
- Which vehicle- and route-specific target-speed profiles are safe and
  repeatable?
- How many repetitions are needed for each scenario, based on a future power
  or coverage analysis?
- What session duration and stopping criteria are appropriate?
- Which session, vehicle-state, callback-arrival, and event/provenance fields
  require a versioned metadata schema extension?
- What statistical adequacy criteria and final dataset size are justified?
- Which final maps and routes should be selected after evaluation?
- What capture schedule does each selected sensor actually produce at the
  proposed 20 Hz target and configured `sensor_tick`?
- What simulation-timestamp synchronization tolerances are acceptable for
  each sensor pair?
- What callback timeout, queue capacity, and finalization wait bounds are
  appropriate? These values must be chosen without silently dropping data.
- What are the optical-flow temporal direction and exact frame association?
  How will coordinate/sign and scale conventions be independently validated
  before any label is used as ground truth?
- What sensor-specific rates are appropriate for supplementary sensors, and
  how should their native measurements be joined to camera frames?
- How should sensor restarts and frame-counter discontinuities be represented
  and handled without pairing across a synchronization boundary?
- What calibration serialization format will be frozen?
- Exact session count, split seed, and resulting realized split proportions.
- Whether latency trials include jitter/loss in addition to the required fixed
  200/500/800 ms delay.

## CARLA 0.9.16 references

- [Sensor reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/) for
  camera attributes, modality output, weather, and semantic-segmentation data.
- [Actors and blueprints](https://carla.readthedocs.io/en/0.9.16/core_actors/)
  for available actor classes, blueprint discovery, spawning, and ownership.
- [Blueprint library](https://carla.readthedocs.io/en/0.9.16/bp_library/) for
  version-specific installed vehicles and walkers; verify exact cyclist/prop
  assets against the running server rather than assuming them.
- [Traffic Manager](https://carla.readthedocs.io/en/0.9.16/adv_traffic_manager/)
  for supported vehicle traffic behavior and deterministic-mode considerations.
- [Synchrony and fixed timestep](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)
  for synchronous world advancement.

