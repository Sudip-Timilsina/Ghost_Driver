"""Synthetic unit tests for the Pilot v3A geometry utilities."""

from __future__ import annotations

import unittest

import numpy as np

from research_dataset.tools.optical_flow_geometry_v3 import (
    GeometricFlow,
    back_project_depth,
    build_target_z_buffer,
    camera_intrinsic_matrix,
    camera_to_world,
    decode_carla_depth_bgra,
    displacement_with_temporal_interpretation,
    filter_visible_correspondences,
    forward_source_grid_flow,
    project_points_to_image,
    reverse_target_grid_flow,
    world_to_camera,
)


def _intrinsics(
    focal: float = 10.0,
    center_x: float = 5.0,
    center_y: float = 5.0,
) -> np.ndarray:
    return np.array(
        [
            [focal, 0.0, center_x],
            [0.0, focal, center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _translation(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = [x, y, z]
    return transform


class DepthDecodingTests(unittest.TestCase):
    def test_decodes_bgra_byte_order_and_metric_distance(self) -> None:
        # The stored pixel is [B, G, R, A]. R=137 and G=65 encode 16777.
        pixels = np.array(
            [[[0, 65, 137, 255], [255, 255, 255, 255]]],
            dtype=np.uint8,
        )
        decoded = decode_carla_depth_bgra(pixels.tobytes(), 2, 1)
        self.assertAlmostEqual(decoded[0, 0], 16777 * 1000 / (256**3 - 1))
        self.assertAlmostEqual(decoded[0, 1], 1000.0)

    def test_rejects_malformed_depth_buffer_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 8 BGRA bytes"):
            decode_carla_depth_bgra(b"\x00" * 7, 2, 1)


class IntrinsicAndBackProjectionTests(unittest.TestCase):
    def test_intrinsics_support_both_pixel_center_hypotheses(self) -> None:
        pixel_centers = camera_intrinsic_matrix(8, 6, 90.0, "pixel_centers")
        image_center = camera_intrinsic_matrix(8, 6, 90.0, "image_center")
        self.assertAlmostEqual(pixel_centers[0, 0], 4.0)
        self.assertAlmostEqual(pixel_centers[1, 1], 4.0)
        self.assertEqual(pixel_centers[0, 2], 3.5)
        self.assertEqual(pixel_centers[1, 2], 2.5)
        self.assertEqual(image_center[0, 2], 4.0)
        self.assertEqual(image_center[1, 2], 3.0)

    def test_axial_and_radial_depth_are_separate_reconstructions(self) -> None:
        intrinsics = _intrinsics(focal=2.0, center_x=1.0, center_y=0.0)
        depth = np.full((1, 3), 2.0, dtype=np.float64)
        axial = back_project_depth(depth, intrinsics, "axial")
        radial = back_project_depth(depth, intrinsics, "radial")

        np.testing.assert_allclose(axial[0, 0], [2.0, -1.0, 0.0])
        np.testing.assert_allclose(axial[0, 1], [2.0, 0.0, 0.0])
        self.assertAlmostEqual(np.linalg.norm(radial[0, 0]), 2.0)
        self.assertLess(radial[0, 0, 0], axial[0, 0, 0])
        self.assertLess(radial[0, 0, 1], 0.0)

    def test_invalid_depth_is_nan_and_optional_mask_is_respected(self) -> None:
        depth = np.array([[0.0, 2.0]], dtype=np.float64)
        valid = np.array([[True, False]])
        points = back_project_depth(depth, _intrinsics(), "axial", valid)
        self.assertTrue(np.isnan(points[0, 0]).all())
        self.assertTrue(np.isnan(points[0, 1]).all())


class ProjectionAndTransformTests(unittest.TestCase):
    def test_known_camera_point_projects_to_expected_pixel(self) -> None:
        points = np.array([[10.0, 2.0, 1.0]])
        result = project_points_to_image(
            points,
            _intrinsics(focal=100.0, center_x=320.0, center_y=240.0),
            width=640,
            height=480,
        )
        np.testing.assert_allclose(result.pixels[0], [340.0, 230.0])
        self.assertTrue(result.in_front[0])
        self.assertTrue(result.in_frame[0])

    def test_project_then_back_project_round_trip(self) -> None:
        intrinsics = _intrinsics()
        points = np.array(
            [[10.0, 2.0, 1.0], [8.0, -1.6, -0.8]],
            dtype=np.float64,
        )
        projected = project_points_to_image(points, intrinsics, 11, 11)
        self.assertTrue(projected.in_frame.all())
        depth = np.zeros((11, 11), dtype=np.float64)
        for point, pixel in zip(points, projected.pixels):
            u, v = np.rint(pixel).astype(int)
            depth[v, u] = point[0]
        reconstructed = back_project_depth(depth, intrinsics, "axial")
        for point, pixel in zip(points, projected.pixels):
            u, v = np.rint(pixel).astype(int)
            np.testing.assert_allclose(reconstructed[v, u], point, atol=1e-12)

    def test_pixel_displacement_and_velocity_are_explicit_alternatives(self) -> None:
        displacement = np.array([[4.0, -2.0]])
        per_interval = displacement_with_temporal_interpretation(
            displacement, 0.05, "pixel_displacement"
        )
        per_second = displacement_with_temporal_interpretation(
            displacement, 0.05, "pixel_velocity"
        )
        np.testing.assert_array_equal(per_interval, displacement)
        np.testing.assert_allclose(per_second, [[80.0, -40.0]])

    def test_camera_world_transform_round_trip(self) -> None:
        camera_to_world_matrix = _translation(3.0, -2.0, 1.0)
        points_camera = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 2.0]])
        points_world = camera_to_world(points_camera, camera_to_world_matrix)
        np.testing.assert_allclose(
            points_world,
            [[4.0, 0.0, 4.0], [-1.0, -1.5, 3.0]],
        )
        np.testing.assert_allclose(
            world_to_camera(points_world, camera_to_world_matrix),
            points_camera,
        )

    def test_points_behind_camera_and_outside_image_are_reported(self) -> None:
        points = np.array([[-1.0, 0.0, 0.0], [1.0, 100.0, 0.0]])
        result = project_points_to_image(points, _intrinsics(), 11, 11)
        self.assertFalse(result.in_front[0])
        self.assertTrue(np.isnan(result.pixels[0]).all())
        self.assertTrue(result.in_front[1])
        self.assertFalse(result.in_frame[1])
        self.assertGreater(result.pixels[1, 0], 10.0)


class GeometricFlowTests(unittest.TestCase):
    def test_identity_camera_transforms_produce_zero_flow(self) -> None:
        depth = np.full((11, 11), 10.0, dtype=np.float64)
        flow = forward_source_grid_flow(
            depth, np.eye(4), np.eye(4), _intrinsics(), "axial"
        )
        self.assertTrue(flow.valid_mask.all())
        np.testing.assert_allclose(flow.displacement_px, 0.0, atol=1e-12)

    def test_explicit_source_mask_excludes_pixels(self) -> None:
        depth = np.full((3, 3), 10.0, dtype=np.float64)
        source_mask = np.ones((3, 3), dtype=bool)
        source_mask[1, 1] = False
        flow = forward_source_grid_flow(
            depth,
            np.eye(4),
            np.eye(4),
            _intrinsics(focal=10.0, center_x=1.0, center_y=1.0),
            "axial",
            source_valid_mask=source_mask,
        )
        self.assertFalse(flow.valid_mask[1, 1])
        self.assertTrue(np.isnan(flow.displacement_px[1, 1]).all())

    def test_pure_forward_translation_produces_radial_expansion(self) -> None:
        depth = np.zeros((11, 11), dtype=np.float64)
        depth[5, 7] = 10.0
        flow = forward_source_grid_flow(
            depth,
            np.eye(4),
            _translation(x=1.0),
            _intrinsics(),
            "axial",
        )
        self.assertTrue(flow.valid_mask[5, 7])
        self.assertAlmostEqual(flow.displacement_px[5, 7, 0], 2.0 / 9.0)
        self.assertAlmostEqual(flow.displacement_px[5, 7, 1], 0.0)

    def test_pure_lateral_translation_sign(self) -> None:
        depth = np.zeros((11, 11), dtype=np.float64)
        depth[5, 5] = 10.0
        flow = forward_source_grid_flow(
            depth,
            np.eye(4),
            _translation(y=1.0),
            _intrinsics(),
            "axial",
        )
        self.assertTrue(flow.valid_mask[5, 5])
        self.assertAlmostEqual(flow.displacement_px[5, 5, 0], -1.0)
        self.assertAlmostEqual(flow.displacement_px[5, 5, 1], 0.0)

    def test_pure_yaw_rotation_direction(self) -> None:
        angle = np.deg2rad(10.0)
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[:3, :3] = [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
        depth = np.zeros((11, 11), dtype=np.float64)
        depth[5, 5] = 10.0
        flow = forward_source_grid_flow(
            depth, np.eye(4), target_pose, _intrinsics(), "axial"
        )
        expected_u = 5.0 - 10.0 * np.tan(angle)
        self.assertTrue(flow.valid_mask[5, 5])
        self.assertAlmostEqual(
            flow.displacement_px[5, 5, 0], expected_u - 5.0
        )

    def test_forward_and_reverse_fields_use_their_own_grids(self) -> None:
        intrinsics = _intrinsics()
        source_depth = np.zeros((11, 11), dtype=np.float64)
        source_depth[5, 5] = 10.0
        target_pose = _translation(y=1.0)
        forward = forward_source_grid_flow(
            source_depth, np.eye(4), target_pose, intrinsics, "axial"
        )

        target_depth = np.zeros((11, 11), dtype=np.float64)
        target_depth[5, 4] = 10.0
        reverse = reverse_target_grid_flow(
            target_depth, target_pose, np.eye(4), intrinsics, "axial"
        )
        self.assertEqual(forward.direction, "forward")
        self.assertEqual(reverse.direction, "reverse")
        self.assertTrue(forward.valid_mask[5, 5])
        self.assertAlmostEqual(forward.displacement_px[5, 5, 0], -1.0)
        self.assertTrue(reverse.valid_mask[5, 4])
        self.assertAlmostEqual(reverse.displacement_px[5, 4, 0], 1.0)


class OcclusionTests(unittest.TestCase):
    def test_z_buffer_keeps_nearest_surface_and_filters_hidden_point(self) -> None:
        flow = GeometricFlow(
            displacement_px=np.zeros((1, 2, 2), dtype=np.float64),
            valid_mask=np.array([[True, True]]),
            projected_target_pixels=np.array(
                [[[1.0, 0.0], [1.0, 0.0]]],
                dtype=np.float64,
            ),
            target_points_camera=np.array(
                [[[5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]],
                dtype=np.float64,
            ),
            direction="forward",
        )
        z_buffer = build_target_z_buffer(flow, width=3, height=1)
        self.assertEqual(z_buffer.depth_forward_m[0, 1], 5.0)
        self.assertEqual(z_buffer.source_index[0, 1], 0)
        np.testing.assert_array_equal(
            z_buffer.source_visible_mask,
            [[True, False]],
        )

        target_depth = np.zeros((1, 3), dtype=np.float64)
        target_depth[0, 1] = 5.0
        visible = filter_visible_correspondences(
            flow,
            target_depth,
            z_buffer,
            target_depth_model="axial",
        )
        np.testing.assert_array_equal(visible, [[True, False]])

    def test_target_depth_mismatch_is_occluded_or_inconsistent(self) -> None:
        flow = GeometricFlow(
            displacement_px=np.zeros((1, 1, 2), dtype=np.float64),
            valid_mask=np.array([[True]]),
            projected_target_pixels=np.array([[[0.0, 0.0]]]),
            target_points_camera=np.array([[[5.0, 0.0, 0.0]]]),
            direction="forward",
        )
        z_buffer = build_target_z_buffer(flow, width=1, height=1)
        visible = filter_visible_correspondences(
            flow,
            np.array([[8.0]]),
            z_buffer,
            target_depth_model="axial",
            absolute_tolerance_m=0.01,
            relative_tolerance=0.0,
        )
        self.assertFalse(visible[0, 0])

    def test_explicit_target_mask_excludes_depth_sample(self) -> None:
        flow = GeometricFlow(
            displacement_px=np.zeros((1, 1, 2), dtype=np.float64),
            valid_mask=np.array([[True]]),
            projected_target_pixels=np.array([[[0.0, 0.0]]]),
            target_points_camera=np.array([[[5.0, 0.0, 0.0]]]),
            direction="forward",
        )
        z_buffer = build_target_z_buffer(flow, width=1, height=1)
        target_mask = np.array([[False]])
        visible = filter_visible_correspondences(
            flow,
            np.array([[5.0]]),
            z_buffer,
            target_depth_model="axial",
            target_valid_mask=target_mask,
        )
        self.assertFalse(visible[0, 0])
        self.assertFalse(target_mask[0, 0])


class AdditionalValidationTests(unittest.TestCase):
    def test_rotated_camera_transform_round_trip(self) -> None:
        angle = np.deg2rad(37.0)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
        transform[:3, 3] = [3.0, -2.0, 1.0]
        points = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 2.0]])
        np.testing.assert_allclose(
            world_to_camera(camera_to_world(points, transform), transform),
            points,
            atol=1e-12,
        )

    def test_invalid_scaled_sheared_and_reflected_transforms_are_rejected(self) -> None:
        scaled = np.eye(4); scaled[0, 0] = 2.0
        sheared = np.eye(4); sheared[0, 1] = 0.2
        reflected = np.eye(4); reflected[0, 0] = -1.0
        for transform in (scaled, sheared, reflected):
            with self.subTest(transform=transform):
                with self.assertRaises(ValueError):
                    camera_to_world(np.array([[1.0, 2.0, 3.0]]), transform)

    def test_invalid_intrinsic_structures_are_rejected(self) -> None:
        bad_final_row = _intrinsics(); bad_final_row[2] = [0.0, 0.0, 2.0]
        skewed = _intrinsics(); skewed[0, 1] = 0.1
        nonpositive_focal = _intrinsics(); nonpositive_focal[0, 0] = 0.0
        for matrix in (bad_final_row, skewed, nonpositive_focal):
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    back_project_depth(np.ones((2, 2)), matrix, "axial")

    def test_radial_depth_projection_round_trip(self) -> None:
        intrinsics = _intrinsics(focal=20.0, center_x=2.0, center_y=2.0)
        radial_distance = 10.0
        depth = np.full((5, 5), np.nan)
        depth[1, 3] = radial_distance
        reconstructed = back_project_depth(depth, intrinsics, "radial")
        point = reconstructed[1, 3]
        self.assertAlmostEqual(float(np.linalg.norm(point)), radial_distance)
        projected = project_points_to_image(point[None, :], intrinsics, 5, 5)
        np.testing.assert_allclose(projected.pixels[0], [3.0, 1.0], atol=1e-12)

    def test_nan_and_infinite_depth_are_invalid(self) -> None:
        depth = np.array([[np.nan, np.inf, -np.inf, 0.0, 2.0]])
        points = back_project_depth(depth, _intrinsics(), "axial")
        self.assertTrue(np.isnan(points[0, :4]).all())
        self.assertTrue(np.isfinite(points[0, 4]).all())

    def test_source_mask_is_explicitly_applied_and_shape_checked(self) -> None:
        depth = np.full((3, 3), 10.0)
        mask = np.ones((3, 3), dtype=bool); mask[1, 1] = False
        flow = forward_source_grid_flow(depth, np.eye(4), np.eye(4), _intrinsics(), "axial", mask)
        self.assertFalse(flow.valid_mask[1, 1])
        self.assertTrue(np.isnan(flow.displacement_px[1, 1]).all())
        with self.assertRaisesRegex(ValueError, "source_valid_mask"):
            forward_source_grid_flow(depth, np.eye(4), np.eye(4), _intrinsics(), "axial", np.ones((2, 2)))

    def test_z_buffer_rounding_boundary_and_out_of_frame_points(self) -> None:
        flow = GeometricFlow(
            displacement_px=np.zeros((1, 3, 2)),
            valid_mask=np.array([[True, True, True]]),
            projected_target_pixels=np.array([[[0.49, 0.0], [0.50, 0.0], [2.51, 0.0]]]),
            target_points_camera=np.array([[[5.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]),
            direction="forward",
        )
        z_buffer = build_target_z_buffer(flow, width=3, height=1)
        self.assertEqual(z_buffer.depth_forward_m[0, 0], 5.0)
        self.assertEqual(z_buffer.depth_forward_m[0, 1], 4.0)
        self.assertTrue(np.isinf(z_buffer.depth_forward_m[0, 2]))
        self.assertTrue(z_buffer.source_visible_mask[0, 0])
        self.assertTrue(z_buffer.source_visible_mask[0, 1])
        self.assertFalse(z_buffer.source_visible_mask[0, 2])

    def test_z_buffer_equal_depth_tie_keeps_lowest_source_index(self) -> None:
        flow = GeometricFlow(
            displacement_px=np.zeros((1, 2, 2)),
            valid_mask=np.array([[True, True]]),
            projected_target_pixels=np.array([[[1.0, 0.0], [1.0, 0.0]]]),
            target_points_camera=np.array([[[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]]),
            direction="forward",
        )
        z_buffer = build_target_z_buffer(flow, width=3, height=1)
        self.assertEqual(z_buffer.source_index[0, 1], 0)
        np.testing.assert_array_equal(z_buffer.source_visible_mask, [[True, True]])

    def test_visibility_filter_rejects_shape_mismatches(self) -> None:
        flow = GeometricFlow(
            displacement_px=np.zeros((1, 1, 2)),
            valid_mask=np.array([[True]]),
            projected_target_pixels=np.array([[[0.0, 0.0]]]),
            target_points_camera=np.array([[[5.0, 0.0, 0.0]]]),
            direction="forward",
        )
        z_buffer = build_target_z_buffer(flow, width=1, height=1)
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            filter_visible_correspondences(flow, np.ones((2, 2)), z_buffer, "axial")
        with self.assertRaisesRegex(ValueError, "target_valid_mask"):
            filter_visible_correspondences(flow, np.ones((1, 1)), z_buffer, "axial", target_valid_mask=np.ones((2, 2)))

    def test_malformed_transform_and_intrinsic_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            camera_to_world(np.array([[1.0, 2.0, 3.0]]), np.eye(3))
        with self.assertRaises(ValueError):
            project_points_to_image(np.array([[1.0, 0.0, 0.0]]), np.eye(2), 1, 1)


if __name__ == "__main__":
    unittest.main()
