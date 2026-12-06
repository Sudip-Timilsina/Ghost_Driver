"""Focused unit tests for the offline optical-flow pilot analyzer."""

from __future__ import annotations

import unittest

import numpy as np

from research_dataset.tests.analyze_optical_flow_pilot_v2 import (
    decode_flow_bytes,
    expected_byte_counts,
    flow_metrics,
)


class FlowDecodingTests(unittest.TestCase):
    def test_expected_raw_byte_counts(self) -> None:
        self.assertEqual(expected_byte_counts(3, 2), (24, 48))

    def test_decodes_little_endian_vx_vy_layout(self) -> None:
        expected = np.array(
            [[[1.25, -2.0], [0.5, 0.0]], [[-0.25, 1.0], [2.0, -1.5]]],
            dtype="<f4",
        )
        decoded = decode_flow_bytes(expected.tobytes(), 2, 2)
        np.testing.assert_array_equal(decoded, expected)

    def test_rejects_wrong_flow_byte_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 16 flow bytes"):
            decode_flow_bytes(b"\x00" * 15, 2, 1)


class FlowMetricTests(unittest.TestCase):
    def test_metrics_ignore_non_finite_pixels_and_count_range_violations(self) -> None:
        flow = np.array(
            [
                [[0.0, 0.0], [3.0, 4.0]],
                [[np.nan, 0.0], [1.0, -1.0]],
            ],
            dtype=np.float32,
        )
        metrics = flow_metrics(flow)
        self.assertEqual(metrics["finite_pixel_count"], 3)
        self.assertEqual(metrics["non_finite_pixel_count"], 1)
        self.assertAlmostEqual(metrics["non_finite_percentage"], 25.0)
        self.assertEqual(metrics["out_of_range_component_count"], 2)
        self.assertAlmostEqual(metrics["vx"]["mean"], 4.0 / 3.0)
        self.assertAlmostEqual(metrics["vy"]["mean"], 1.0)
        self.assertAlmostEqual(metrics["magnitude"]["median"], 1.41421356, places=5)

    def test_all_non_finite_flow_has_null_statistics(self) -> None:
        metrics = flow_metrics(np.full((1, 2, 2), np.nan, dtype=np.float32))
        self.assertEqual(metrics["finite_pixel_count"], 0)
        self.assertIsNone(metrics["vx"])
        self.assertIsNone(metrics["magnitude"])
        self.assertEqual(metrics["non_finite_percentage"], 100.0)


if __name__ == "__main__":
    unittest.main()
