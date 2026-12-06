"""Geometric optical-flow reference utilities for CARLA Pilot v3A.

These helpers do not connect to CARLA. They operate on depth arrays, camera
intrinsics, and explicit 4x4 camera-to-world transforms. CARLA camera-local
coordinates are represented as X forward, Y right, Z up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


DepthModel = Literal["axial", "radial"]
PixelCenterConvention = Literal["pixel_centers", "image_center"]
TemporalInterpretation = Literal["pixel_displacement", "pixel_velocity"]
FlowDirection = Literal["forward", "reverse"]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

__all__ = [
    "DepthModel",
    "FlowDirection",
    "GeometricFlow",
    "PixelCenterConvention",
    "ProjectedPoints",
    "TargetZBuffer",
    "TemporalInterpretation",
    "displacement_with_temporal_interpretation",
    "back_project_depth",
    "build_target_z_buffer",
    "camera_intrinsic_matrix",
    "camera_to_world",
    "decode_carla_depth_bgra",
    "filter_visible_correspondences",
    "forward_source_grid_flow",
    "project_points_to_image",
    "reverse_target_grid_flow",
    "world_to_camera",
]


@dataclass(frozen=True)
class ProjectedPoints:
    """Image projections and validity flags for camera-local 3D points."""

    pixels: FloatArray
    in_front: BoolArray
    in_frame: BoolArray


@dataclass(frozen=True)
class GeometricFlow:
    """A displacement field and the projected 3D correspondences behind it.

    ``displacement_px`` is a geometric pixel displacement over one supplied
    source-to-target measurement interval. It is not a pixel velocity.
    """

    displacement_px: FloatArray
    valid_mask: BoolArray
    projected_target_pixels: FloatArray
    target_points_camera: FloatArray
    direction: FlowDirection


@dataclass(frozen=True)
class TargetZBuffer:
    """Nearest projected source-point depth at each target-frame pixel."""

    depth_forward_m: FloatArray
    source_index: IntArray
    source_visible_mask: BoolArray


def decode_carla_depth_bgra(
    raw_data: bytes | bytearray | memoryview,
    width: int,
    height: int,
) -> FloatArray:
    """Decode CARLA's packed depth image from BGRA bytes into meters.

    CARLA's depth encoding stores the least-significant byte in R, then G,
    then B. The image buffer itself is BGRA, so the byte indices differ from
    the formula's channel names.
    """
    _validate_dimensions(width, height)
    expected_size = width * height * 4
    if len(raw_data) != expected_size:
        raise ValueError(
            f"Expected {expected_size} BGRA bytes, got {len(raw_data)}"
        )

    bgra = np.frombuffer(raw_data, dtype=np.uint8).reshape(height, width, 4)
    blue = bgra[:, :, 0].astype(np.float64)
    green = bgra[:, :, 1].astype(np.float64)
    red = bgra[:, :, 2].astype(np.float64)
    packed = red + 256.0 * green + 65536.0 * blue
    return packed * (1000.0 / (256**3 - 1))


def camera_intrinsic_matrix(
    width: int,
    height: int,
    horizontal_fov_degrees: float,
    pixel_center_convention: PixelCenterConvention = "pixel_centers",
) -> FloatArray:
    """Create a pinhole K matrix from horizontal FOV and image dimensions.

    ``pixel_centers`` uses ((W - 1) / 2, (H - 1) / 2). ``image_center`` uses
    (W / 2, H / 2). Both are explicit hypotheses; neither is selected by
    evidence from a particular CARLA render.
    """
    _validate_dimensions(width, height)
    if (
        not np.isfinite(horizontal_fov_degrees)
        or not 0.0 < horizontal_fov_degrees < 180.0
    ):
        raise ValueError("Horizontal FOV must be finite and between 0 and 180 degrees")
    if pixel_center_convention == "pixel_centers":
        principal_x = (width - 1.0) / 2.0
        principal_y = (height - 1.0) / 2.0
    elif pixel_center_convention == "image_center":
        principal_x = width / 2.0
        principal_y = height / 2.0
    else:
        raise ValueError(
            "pixel_center_convention must be 'pixel_centers' or 'image_center'"
        )

    focal_x = width / (
        2.0 * np.tan(np.deg2rad(horizontal_fov_degrees) / 2.0)
    )
    # This assumes square pixels and a rectilinear pinhole camera.
    focal_y = focal_x
    return np.array(
        [
            [focal_x, 0.0, principal_x],
            [0.0, focal_y, principal_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def displacement_with_temporal_interpretation(
    displacement_px: ArrayLike,
    interval_seconds: float,
    interpretation: TemporalInterpretation,
) -> FloatArray:
    """Keep pixel displacement distinct from an explicitly requested velocity.

    CARLA documentation describes projected pixel velocity but does not fully
    specify its time basis. This helper does not choose that interpretation:
    callers must request either pixel displacement per measured interval or
    pixels per second. It applies no spatial scale factor.
    """
    displacement = np.asarray(displacement_px, dtype=np.float64)
    if displacement.ndim < 1 or displacement.shape[-1] != 2:
        raise ValueError("displacement_px must have a final dimension of two")
    if not np.isfinite(interval_seconds) or interval_seconds <= 0.0:
        raise ValueError("interval_seconds must be finite and positive")
    if interpretation == "pixel_displacement":
        return displacement.copy()
    if interpretation == "pixel_velocity":
        return displacement / interval_seconds
    raise ValueError(
        "interpretation must be 'pixel_displacement' or 'pixel_velocity'"
    )


def back_project_depth(
    depth_m: ArrayLike,
    intrinsics: ArrayLike,
    depth_model: DepthModel,
    valid_mask: ArrayLike | None = None,
) -> FloatArray:
    """Back-project a depth image into CARLA camera-local XYZ coordinates.

    The returned last axis is [X forward, Y right, Z up]. Invalid/non-positive
    depth values become NaN. ``depth_model`` must explicitly choose whether
    decoded depth is axial (camera-forward distance) or radial (ray distance).
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth_m must be a two-dimensional array")
    if depth_model not in ("axial", "radial"):
        raise ValueError("depth_model must be 'axial' or 'radial'")
    matrix = _validate_intrinsics(intrinsics)

    height, width = depth.shape
    columns, rows = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    pixels_h = np.stack(
        [columns, rows, np.ones_like(columns)],
        axis=-1,
    )
    inverse_k = np.linalg.inv(matrix)
    cv_rays = pixels_h @ inverse_k.T
    ray_scale = cv_rays[:, :, 2]
    ray_valid = np.isfinite(ray_scale) & (np.abs(ray_scale) > 1e-12)
    normalized_rays = np.full_like(cv_rays, np.nan)
    normalized_rays[ray_valid] = cv_rays[ray_valid] / ray_scale[ray_valid, None]

    valid = np.isfinite(depth) & (depth > 0.0) & ray_valid
    if valid_mask is not None:
        supplied_mask = np.asarray(valid_mask, dtype=bool)
        if supplied_mask.shape != depth.shape:
            raise ValueError("valid_mask must have the same shape as depth_m")
        valid &= supplied_mask

    cv_points = np.full((*depth.shape, 3), np.nan, dtype=np.float64)
    if depth_model == "axial":
        cv_points[valid] = normalized_rays[valid] * depth[valid, None]
    else:
        directions = normalized_rays[valid]
        lengths = np.linalg.norm(directions, axis=1)
        usable = lengths > 1e-12
        valid_indices = np.flatnonzero(valid)
        cv_points_flat = cv_points.reshape(-1, 3)
        cv_points_flat[valid_indices[usable]] = (
            directions[usable]
            / lengths[usable, None]
            * depth.reshape(-1)[valid_indices[usable], None]
        )

    # Convert pinhole [right, down, forward] into CARLA [forward, right, up].
    return np.stack(
        [cv_points[:, :, 2], cv_points[:, :, 0], -cv_points[:, :, 1]],
        axis=-1,
    )


def camera_to_world(points_camera: ArrayLike, camera_to_world_matrix: ArrayLike) -> FloatArray:
    """Transform points from camera-local CARLA XYZ to world coordinates.

    Matrices use column-vector convention: ``p_world = T_world_camera @ p_camera``.
    """
    points = _validate_points(points_camera)
    transform = _validate_transform(camera_to_world_matrix)
    return _apply_affine_transform(points, transform)


def world_to_camera(points_world: ArrayLike, camera_to_world_matrix: ArrayLike) -> FloatArray:
    """Transform world points into camera-local CARLA XYZ coordinates."""
    points = _validate_points(points_world)
    transform = _validate_transform(camera_to_world_matrix)
    inverse = np.linalg.inv(transform)
    return _apply_affine_transform(points, inverse)


def project_points_to_image(
    points_camera: ArrayLike,
    intrinsics: ArrayLike,
    width: int,
    height: int,
) -> ProjectedPoints:
    """Project CARLA camera-local points into image pixels.

    Pixel coordinates are continuous, with integer coordinates denoting pixel
    centers. Points behind the camera have NaN coordinates; points in front but
    outside the image retain their projected coordinates and have ``in_frame``
    set to false.
    """
    _validate_dimensions(width, height)
    points = _validate_points(points_camera)
    matrix = _validate_intrinsics(intrinsics)
    front = np.isfinite(points).all(axis=-1) & (points[..., 0] > 0.0)
    pixels = np.full((*points.shape[:-1], 2), np.nan, dtype=np.float64)
    if np.any(front):
        # CARLA [forward, right, up] -> pinhole [right, down, forward].
        cv_points = np.stack(
            [
                points[..., 1][front],
                -points[..., 2][front],
                points[..., 0][front],
            ],
            axis=-1,
        )
        projected_h = cv_points @ matrix.T
        denominator = projected_h[:, 2]
        usable = np.isfinite(projected_h).all(axis=1) & (
            np.abs(denominator) > 1e-12
        )
        front_indices = np.flatnonzero(front)
        flat_pixels = pixels.reshape(-1, 2)
        valid_indices = front_indices[usable]
        flat_pixels[valid_indices] = (
            projected_h[usable, :2] / denominator[usable, None]
        )

    in_frame = (
        front
        & np.isfinite(pixels).all(axis=-1)
        & (pixels[..., 0] >= 0.0)
        & (pixels[..., 0] < width)
        & (pixels[..., 1] >= 0.0)
        & (pixels[..., 1] < height)
    )
    return ProjectedPoints(pixels=pixels, in_front=front, in_frame=in_frame)


def forward_source_grid_flow(
    depth_source_m: ArrayLike,
    source_camera_to_world: ArrayLike,
    target_camera_to_world: ArrayLike,
    intrinsics: ArrayLike,
    depth_model: DepthModel,
    source_valid_mask: ArrayLike | None = None,
) -> GeometricFlow:
    """Compute forward displacement indexed on the source image grid.

    Each valid source depth pixel is back-projected, transformed through world
    space, and projected into the target camera. Output vectors are pixel
    displacements over this measurement interval, not pixels per second.
    """
    depth = np.asarray(depth_source_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth_source_m must be a two-dimensional array")
    height, width = depth.shape
    if source_valid_mask is not None:
        source_mask = np.asarray(source_valid_mask, dtype=bool)
        if source_mask.shape != depth.shape:
            raise ValueError("source_valid_mask must have the same shape as depth_source_m")
    else:
        source_mask = None
    points_source = back_project_depth(
        depth,
        intrinsics,
        depth_model,
        valid_mask=source_mask,
    )
    points_world = camera_to_world(points_source, source_camera_to_world)
    points_target = world_to_camera(points_world, target_camera_to_world)
    projection = project_points_to_image(
        points_target, intrinsics, width=width, height=height
    )

    columns, rows = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    source_pixels = np.stack([columns, rows], axis=-1)
    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & projection.in_front
        & projection.in_frame
    )
    if source_valid_mask is not None:
        supplied_mask = np.asarray(source_valid_mask, dtype=bool)
        if supplied_mask.shape != depth.shape:
            raise ValueError("source_valid_mask must have the same shape as depth_source_m")
        valid &= supplied_mask
    displacement = np.full((*depth.shape, 2), np.nan, dtype=np.float64)
    displacement[valid] = (
        projection.pixels[valid] - source_pixels[valid]
    )
    return GeometricFlow(
        displacement_px=displacement,
        valid_mask=valid,
        projected_target_pixels=projection.pixels,
        target_points_camera=points_target,
        direction="forward",
    )


def reverse_target_grid_flow(
    depth_target_m: ArrayLike,
    target_camera_to_world: ArrayLike,
    source_camera_to_world: ArrayLike,
    intrinsics: ArrayLike,
    depth_model: DepthModel,
    target_valid_mask: ArrayLike | None = None,
) -> GeometricFlow:
    """Compute reverse displacement indexed on the target image grid.

    This is a separate target-to-source calculation using target-frame depth;
    it is not the forward field negated or resampled.
    """
    flow = forward_source_grid_flow(
        depth_source_m=depth_target_m,
        source_camera_to_world=target_camera_to_world,
        target_camera_to_world=source_camera_to_world,
        intrinsics=intrinsics,
        depth_model=depth_model,
        source_valid_mask=target_valid_mask,
    )
    return GeometricFlow(
        displacement_px=flow.displacement_px,
        valid_mask=flow.valid_mask,
        projected_target_pixels=flow.projected_target_pixels,
        target_points_camera=flow.target_points_camera,
        direction="reverse",
    )


def build_target_z_buffer(
    flow: GeometricFlow,
    width: int,
    height: int,
    z_tolerance_m: float = 1e-6,
) -> TargetZBuffer:
    """Approximate target visibility with a forward-splatted z-buffer.

    Projected source points are assigned to the nearest target pixel center.
    The buffer's depth is camera-forward X in meters. Multiple source pixels
    that land on the same target pixel are resolved by nearest depth. This is
    a discrete forward-splatting approximation: it can leave holes where no
    source point lands and is not a complete visibility/occlusion solution.
    """
    _validate_dimensions(width, height)
    if not np.isfinite(z_tolerance_m) or z_tolerance_m < 0.0:
        raise ValueError("z_tolerance_m must be finite and non-negative")
    if flow.valid_mask.shape != flow.target_points_camera.shape[:-1]:
        raise ValueError("Flow validity mask and target points have incompatible shapes")
    if flow.projected_target_pixels.shape != (*flow.valid_mask.shape, 2):
        raise ValueError("Projected pixels and flow validity mask have incompatible shapes")

    points = flow.target_points_camera
    pixels = flow.projected_target_pixels
    valid = (
        flow.valid_mask
        & np.isfinite(points).all(axis=-1)
        & (points[..., 0] > 0.0)
        & np.isfinite(pixels).all(axis=-1)
    )
    target_x = np.zeros(flow.valid_mask.shape, dtype=np.int64)
    target_y = np.zeros(flow.valid_mask.shape, dtype=np.int64)
    target_x[valid] = np.floor(pixels[..., 0][valid] + 0.5).astype(np.int64)
    target_y[valid] = np.floor(pixels[..., 1][valid] + 0.5).astype(np.int64)
    valid &= (
        (target_x >= 0)
        & (target_x < width)
        & (target_y >= 0)
        & (target_y < height)
    )

    z_buffer = np.full((height, width), np.inf, dtype=np.float64)
    index_buffer = np.full(
        (height, width), np.iinfo(np.int64).max, dtype=np.int64
    )
    source_indices = np.arange(flow.valid_mask.size, dtype=np.int64).reshape(
        flow.valid_mask.shape
    )
    if np.any(valid):
        flat_target_indices = (
            target_y[valid] * width + target_x[valid]
        )
        forward_depths = points[..., 0][valid]
        np.minimum.at(z_buffer.reshape(-1), flat_target_indices, forward_depths)

        nearest = (
            forward_depths
            <= z_buffer.reshape(-1)[flat_target_indices] + 1e-12
        )
        np.minimum.at(
            index_buffer.reshape(-1),
            flat_target_indices[nearest],
            source_indices[valid][nearest],
        )
    else:
        forward_depths = np.empty(0, dtype=np.float64)
        flat_target_indices = np.empty(0, dtype=np.int64)
        nearest = np.empty(0, dtype=bool)

    index_buffer[index_buffer == np.iinfo(np.int64).max] = -1
    source_visible = np.zeros(flow.valid_mask.shape, dtype=bool)
    if np.any(valid):
        nearest_with_tolerance = (
            forward_depths
            <= z_buffer.reshape(-1)[flat_target_indices] + z_tolerance_m
        )
        source_visible[valid] = nearest_with_tolerance

    return TargetZBuffer(
        depth_forward_m=z_buffer,
        source_index=index_buffer,
        source_visible_mask=source_visible,
    )


def filter_visible_correspondences(
    flow: GeometricFlow,
    target_depth_m: ArrayLike,
    target_z_buffer: TargetZBuffer,
    target_depth_model: DepthModel,
    absolute_tolerance_m: float = 0.02,
    relative_tolerance: float = 0.01,
    target_valid_mask: ArrayLike | None = None,
) -> BoolArray:
    """Filter flow correspondences using z-buffer and measured target depth.

    A correspondence must be the nearest projected source point at its target
    pixel and agree with the decoded target depth. The depth comparison model
    is explicit because axial and radial depth are separate hypotheses.
    """
    target_depth = np.asarray(target_depth_m, dtype=np.float64)
    if target_depth.ndim != 2:
        raise ValueError("target_depth_m must be a two-dimensional array")
    if target_depth_model not in ("axial", "radial"):
        raise ValueError("target_depth_model must be 'axial' or 'radial'")
    if (
        not np.isfinite(absolute_tolerance_m)
        or absolute_tolerance_m < 0.0
        or not np.isfinite(relative_tolerance)
        or relative_tolerance < 0.0
    ):
        raise ValueError("Depth tolerances must be finite and non-negative")
    if target_z_buffer.depth_forward_m.shape != target_depth.shape:
        raise ValueError("Target depth and z-buffer dimensions must match")
    if target_z_buffer.source_visible_mask.shape != flow.valid_mask.shape:
        raise ValueError("Z-buffer source mask and flow field shapes must match")
    if target_valid_mask is None:
        target_depth_valid = np.isfinite(target_depth) & (target_depth > 0.0)
    else:
        target_depth_valid = np.asarray(target_valid_mask, dtype=bool).copy()
        if target_depth_valid.shape != target_depth.shape:
            raise ValueError("target_valid_mask must match target_depth_m")
        target_depth_valid &= np.isfinite(target_depth) & (target_depth > 0.0)

    pixels = flow.projected_target_pixels
    points = flow.target_points_camera
    height, width = target_depth.shape
    valid = (
        flow.valid_mask
        & target_z_buffer.source_visible_mask
        & np.isfinite(pixels).all(axis=-1)
        & np.isfinite(points).all(axis=-1)
    )
    target_x = np.zeros(flow.valid_mask.shape, dtype=np.int64)
    target_y = np.zeros(flow.valid_mask.shape, dtype=np.int64)
    target_x[valid] = np.floor(pixels[..., 0][valid] + 0.5).astype(np.int64)
    target_y[valid] = np.floor(pixels[..., 1][valid] + 0.5).astype(np.int64)
    valid &= (
        (target_x >= 0)
        & (target_x < width)
        & (target_y >= 0)
        & (target_y < height)
    )

    projected_depth = (
        points[..., 0]
        if target_depth_model == "axial"
        else np.linalg.norm(points, axis=-1)
    )
    visible = np.zeros(flow.valid_mask.shape, dtype=bool)
    if np.any(valid):
        observed_depth = target_depth[target_y[valid], target_x[valid]]
        observed_valid = target_depth_valid[target_y[valid], target_x[valid]]
        expected_depth = projected_depth[valid]
        tolerance = absolute_tolerance_m + relative_tolerance * expected_depth
        depth_matches = (
            observed_valid
            & (np.abs(observed_depth - expected_depth) <= tolerance)
        )
        visible[valid] = depth_matches
    return visible


def _validate_dimensions(width: int, height: int) -> None:
    if not isinstance(width, int) or not isinstance(height, int):
        raise TypeError("Image width and height must be integers")
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")


def _validate_intrinsics(intrinsics: ArrayLike) -> FloatArray:
    """Validate a zero-skew pinhole intrinsic matrix.

    The supported form is [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
    with positive focal lengths. Numerical structure checks use atol=1e-9.
    """
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Intrinsics must be a finite 3x3 matrix")
    if not np.allclose(matrix[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-9):
        raise ValueError("Intrinsics final row must be [0, 0, 1]")
    if not np.isclose(matrix[0, 1], 0.0, rtol=0.0, atol=1e-9) or not np.isclose(
        matrix[1, 0], 0.0, rtol=0.0, atol=1e-9
    ):
        raise ValueError("Skew and off-diagonal intrinsic terms are unsupported")
    if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
        raise ValueError("Intrinsic focal lengths fx and fy must be positive")
    return matrix


def _validate_transform(transform: ArrayLike) -> FloatArray:
    """Validate a rigid camera-to-world transform.

    Rotation checks use rtol=0 and atol=1e-6 for R.T @ R == I and
    det(R) == +1. Scaling, shear, and reflections are rejected.
    """
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Transform must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-9):
        raise ValueError("Transform must use homogeneous column-vector form")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6):
        raise ValueError("Transform rotation block must be orthonormal (no scale or shear)")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("Transform rotation determinant must be approximately +1 (no reflection)")
    return matrix


def _validate_points(points: ArrayLike) -> FloatArray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != 3:
        raise ValueError("Points must have a final dimension of three")
    return array


def _apply_affine_transform(points: FloatArray, transform: FloatArray) -> FloatArray:
    return points @ transform[:3, :3].T + transform[:3, 3]
