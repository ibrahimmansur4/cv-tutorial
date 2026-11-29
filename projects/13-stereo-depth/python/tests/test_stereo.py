"""Tests for stereo depth estimation.

Every pair is rendered by the project, so each test knows the true disparity of
every pixel and which pixels are occluded.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src import synth
from src.app import build_parser, load_pair, main, resolve_config
from src.colorize import (
    COLORMAPS,
    colorize_depth,
    colorize_disparity,
    error_map,
    grid,
    label,
    scale_bar,
)
from src.errors import ConfigurationError, MatchingError, MediaError, RigError
from src.matchers import (
    DISPARITY_SCALE,
    MatcherConfig,
    build_matcher,
    compute,
    compute_filtered,
    left_right_check,
)
from src.metrics import (
    depth_error_by_distance,
    region_scores,
    score_depth,
    score_disparity,
)
from src.rig import StereoRig, point_cloud, write_ply


@contextlib.contextmanager
def quiet():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        yield buffer


def rig() -> StereoRig:
    return StereoRig.from_fov(640, 480, 60.0, 0.12)


def scene(kind: str = "staircase", **kwargs):
    return synth.build_scene(kind, rig=rig(), **kwargs)


def sgbm(**kwargs) -> MatcherConfig:
    return MatcherConfig(algorithm="sgbm", block_size=7, **kwargs)


def bm(**kwargs) -> MatcherConfig:
    return MatcherConfig(algorithm="bm", block_size=15, **kwargs)


# --------------------------------------------------------------------------
# The rig and its geometry
# --------------------------------------------------------------------------


class RigTests(unittest.TestCase):
    def test_focal_from_field_of_view_round_trips(self):
        self.assertAlmostEqual(rig().horizontal_fov, 60.0, places=6)

    def test_disparity_and_depth_are_inverses(self):
        """Z = fB/d, in both directions, is the whole of stereo geometry."""
        unit = rig()
        depth = np.array([[1.0, 2.0, 5.0, 10.0]], dtype=np.float32)
        disparity = unit.disparity_from_depth(depth)
        self.assertTrue(np.allclose(unit.depth_from_disparity(disparity), depth, rtol=1e-5))

    def test_a_known_depth_gives_a_known_disparity(self):
        unit = StereoRig(focal=500.0, baseline=0.1, cx=320, cy=240, width=640, height=480)
        # f*B = 50 pixel-metres, so a point at 2 m has a disparity of 25 px.
        self.assertAlmostEqual(
            float(unit.disparity_from_depth(np.array([[2.0]]))[0, 0]), 25.0, places=4
        )

    def test_zero_disparity_is_no_match_not_infinite_depth(self):
        """Dividing by it would produce an infinity that poisons every average."""
        depth = rig().depth_from_disparity(np.array([[0.0, 10.0]], dtype=np.float32))
        self.assertEqual(float(depth[0, 0]), 0.0)
        self.assertGreater(float(depth[0, 1]), 0.0)

    def test_negative_disparity_is_also_rejected(self):
        self.assertEqual(float(rig().depth_from_disparity(np.array([[-5.0]]))[0, 0]), 0.0)

    def test_depth_resolution_grows_with_the_square_of_distance(self):
        """The single most important fact about stereo accuracy."""
        unit = rig()
        near = unit.depth_resolution(1.0)
        far = unit.depth_resolution(10.0)
        self.assertAlmostEqual(far / near, 100.0, places=4)

    def test_depth_resolution_improves_with_baseline(self):
        wide = StereoRig.from_fov(640, 480, 60.0, 0.24)
        narrow = StereoRig.from_fov(640, 480, 60.0, 0.12)
        self.assertAlmostEqual(
            narrow.depth_resolution(2.0) / wide.depth_resolution(2.0), 2.0, places=4
        )

    def test_depth_resolution_rejects_a_non_positive_depth(self):
        with self.assertRaises(ConfigurationError):
            rig().depth_resolution(0.0)

    def test_search_range_sets_a_near_limit(self):
        """Anything closer than this simply is not searched for."""
        unit = rig()
        self.assertAlmostEqual(
            unit.min_depth(96), unit.focal_times_baseline / 96.0, places=6
        )

    def test_impossible_geometry_is_rejected(self):
        for kwargs in (
            {"focal": 0.0},
            {"baseline": 0.0},
            {"width": 0},
        ):
            base = {
                "focal": 500.0, "baseline": 0.1, "cx": 1.0, "cy": 1.0,
                "width": 10, "height": 10,
            }
            base.update(kwargs)
            with self.assertRaises(RigError):
                StereoRig(**base)  # type: ignore[arg-type]

    def test_q_matrix_recovers_the_right_depth(self):
        """The sign of the -1/B term is where hand-built Q matrices go wrong."""
        unit = rig()
        disparity = np.full((4, 4), 20.0, dtype=np.float32)
        points = cv2.reprojectImageTo3D(disparity, unit.q_matrix)
        expected = unit.focal_times_baseline / 20.0
        self.assertAlmostEqual(float(points[2, 2, 2]), expected, places=3)

    def test_rig_round_trips_through_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rig.json"
            rig().save(path)
            self.assertEqual(StereoRig.load(path).as_dict(), rig().as_dict())

    def test_missing_rig_field_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rig.json"
            path.write_text(json.dumps({"focal": 1.0}), encoding="utf-8")
            with self.assertRaises(RigError):
                StereoRig.load(path)

    def test_malformed_rig_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rig.json"
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(RigError):
                StereoRig.load(path)


class PointCloudTests(unittest.TestCase):
    def test_a_cloud_is_produced_with_a_validity_mask(self):
        disparity = np.zeros((20, 20), dtype=np.float32)
        disparity[5:15, 5:15] = 30.0
        points, valid = point_cloud(disparity, rig())
        self.assertEqual(points.shape, (20, 20, 3))
        self.assertEqual(int(valid.sum()), 100)

    def test_ply_is_written_with_the_right_count(self):
        disparity = np.zeros((10, 10), dtype=np.float32)
        disparity[2:5, 2:5] = 25.0
        points, valid = point_cloud(disparity, rig())
        colours = np.full((10, 10, 3), 128, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cloud.ply"
            written = write_ply(path, points, colours, valid)
            text = path.read_text(encoding="utf-8")
        self.assertEqual(written, 9)
        self.assertIn("element vertex 9", text)
        self.assertTrue(text.startswith("ply"))


# --------------------------------------------------------------------------
# Scene synthesis
# --------------------------------------------------------------------------


class SynthTests(unittest.TestCase):
    def test_a_pair_is_rendered_at_the_rig_size(self):
        rendered = scene()
        self.assertEqual(rendered.left.shape[:2], (480, 640))
        self.assertEqual(rendered.right.shape, rendered.left.shape)

    def test_the_true_disparity_matches_the_surface_depths(self):
        """The ground truth has to be right or nothing measured against it is."""
        rendered = scene("occlusion")
        for surface in rendered.surfaces:
            expected = rendered.rig.focal_times_baseline / surface.depth
            present = np.isclose(rendered.disparity, expected, atol=0.5)
            self.assertGreater(int(present.sum()), 500, surface.name)

    def test_a_nearer_surface_has_a_larger_disparity(self):
        rendered = scene("occlusion")
        near = rendered.rig.focal_times_baseline / 0.9
        far = rendered.rig.focal_times_baseline / 10.0
        self.assertGreater(near, far)
        self.assertAlmostEqual(float(rendered.disparity.max()), near, delta=0.5)

    def test_the_right_view_is_shifted_left(self):
        """The whole of stereo in one assertion."""
        unit = rig()
        surfaces = [
            synth.Surface(
                2.0, (100, 100, 200, 200), synth.texture(200, 200, seed=1), "block"
            )
        ]
        rendered = synth.render(unit, surfaces)
        shift = int(round(unit.focal_times_baseline / 2.0))
        left_patch = rendered.left[150, 100 + 20 : 100 + 60]
        right_patch = rendered.right[150, 100 - shift + 20 : 100 - shift + 60]
        self.assertTrue(np.array_equal(left_patch, right_patch))

    def test_occlusions_are_found_behind_a_near_object(self):
        rendered = scene("occlusion")
        self.assertGreater(float(rendered.occluded.mean()), 0.02)
        self.assertLess(float(rendered.occluded.mean()), 0.3)

    def test_a_closer_object_occludes_more(self):
        """The occluded band is as wide as the disparity difference."""
        unit = rig()
        widths = []
        for depth in (3.0, 1.0):
            surfaces = [
                synth.Surface(10.0, (0, 0, 640, 480), synth.texture(640, 480, seed=0), "bg"),
                synth.Surface(
                    depth, (200, 100, 200, 250), synth.texture(200, 250, seed=2), "block"
                ),
            ]
            widths.append(float(synth.render(unit, surfaces).occluded.mean()))
        self.assertGreater(widths[1], widths[0])

    def test_matchable_excludes_occluded_pixels(self):
        rendered = scene("occlusion")
        self.assertFalse((rendered.matchable & rendered.occluded).any())

    def test_every_scene_renders(self):
        for kind in synth.SCENES:
            rendered = scene(kind)
            self.assertGreater(float(rendered.disparity.max()), 1.0, kind)

    def test_unknown_scene_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            scene("spiral")

    def test_a_non_positive_depth_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            synth.render(rig(), [synth.Surface(0.0, (0, 0, 10, 10), synth.flat(10, 10))])

    def test_an_empty_scene_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            synth.render(rig(), [])

    def test_noise_changes_pixels_but_not_the_truth(self):
        plain = scene()
        noisy = scene(noise=12.0)
        self.assertFalse(np.array_equal(plain.left, noisy.left))
        self.assertTrue(np.array_equal(plain.disparity, noisy.disparity))

    def test_exposure_brightens_only_the_right_camera(self):
        rendered = scene(exposure=1.5)
        plain = scene()
        self.assertTrue(np.array_equal(rendered.left, plain.left))
        self.assertGreater(float(rendered.right.mean()), float(plain.right.mean()))

    def test_a_flat_patch_has_no_texture_to_match(self):
        patch = synth.flat(50, 50)
        self.assertEqual(float(patch.std()), 0.0)

    def test_a_periodic_patch_repeats(self):
        """The case that produces confident wrong matches rather than holes."""
        patch = synth.periodic(64, 10, period=16)
        row = patch[0, :, 0].astype(np.int32)
        self.assertTrue(np.array_equal(row[:16], row[16:32]))


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


class MatcherConfigTests(unittest.TestCase):
    def test_a_disparity_range_must_be_a_multiple_of_sixteen(self):
        with self.assertRaises(ConfigurationError):
            MatcherConfig(num_disparities=100)

    def test_a_zero_disparity_range_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            MatcherConfig(num_disparities=0)

    def test_an_even_block_size_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            MatcherConfig(block_size=8)

    def test_a_tiny_block_size_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            MatcherConfig(block_size=1)

    def test_an_unknown_algorithm_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            MatcherConfig(algorithm="magic")

    def test_bm_rejects_an_oversized_block(self):
        with self.assertRaises(ConfigurationError):
            MatcherConfig(algorithm="bm", block_size=65)

    def test_both_matchers_build(self):
        for config in (bm(), sgbm()):
            self.assertIsNotNone(build_matcher(config))

    def test_an_unknown_sgbm_mode_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            build_matcher(sgbm(mode="turbo"))


class ComputeTests(unittest.TestCase):
    def test_disparity_is_recovered_accurately(self):
        rendered = scene("staircase")
        disparity = compute(rendered.left, rendered.right, sgbm())
        score = score_disparity(disparity, rendered.disparity, occluded=rendered.occluded)
        self.assertGreater(score.density, 0.8)
        self.assertLess(score.bad_2, 5.0)

    def test_both_algorithms_work(self):
        rendered = scene("staircase")
        for config in (bm(), sgbm()):
            disparity = compute(rendered.left, rendered.right, config)
            score = score_disparity(disparity, rendered.disparity, occluded=rendered.occluded)
            self.assertLess(score.bad_2, 5.0, config.algorithm)

    def test_the_fixed_point_scale_is_undone(self):
        """OpenCV returns disparity times 16; forgetting it gives depths 16x small."""
        rendered = scene("staircase")
        matcher = build_matcher(sgbm())
        raw = matcher.compute(rendered.left, rendered.right)
        scaled = compute(rendered.left, rendered.right, sgbm())
        answered = scaled > 0
        self.assertTrue(
            np.allclose(scaled[answered], raw.astype(np.float32)[answered] / DISPARITY_SCALE)
        )

    def test_failures_are_reported_as_zero_not_as_a_negative(self):
        rendered = scene("textureless")
        disparity = compute(rendered.left, rendered.right, sgbm())
        self.assertGreaterEqual(float(disparity.min()), 0.0)

    def test_mismatched_image_sizes_are_reported(self):
        with self.assertRaises(MatchingError) as caught:
            compute(np.zeros((10, 10, 3), np.uint8), np.zeros((20, 20, 3), np.uint8))
        self.assertIn("rectified", str(caught.exception))

    def test_empty_input_is_reported(self):
        with self.assertRaises(MatchingError):
            compute(np.zeros((0, 0), np.uint8), np.zeros((0, 0), np.uint8))

    def test_a_search_range_that_is_too_small_misses_near_objects(self):
        """The near limit is a hard horizon, not a quality problem."""
        rendered = scene("occlusion")  # nearest surface at 0.90 m
        narrow = compute(rendered.left, rendered.right, sgbm(num_disparities=32))
        wide = compute(rendered.left, rendered.right, sgbm(num_disparities=96))
        near = rendered.disparity > (rendered.rig.focal_times_baseline / 1.2)
        narrow_score = np.abs(narrow[near] - rendered.disparity[near]) <= 2.0
        wide_score = np.abs(wide[near] - rendered.disparity[near]) <= 2.0
        self.assertLess(float(narrow_score.mean()), float(wide_score.mean()))

    def test_sgbm_answers_more_of_an_ambiguous_scene_than_bm(self):
        """SGBM's smoothness prior fills in where there is no local evidence."""
        rendered = scene("textureless")
        bm_score = score_disparity(
            compute(rendered.left, rendered.right, bm()),
            rendered.disparity,
            occluded=rendered.occluded,
        )
        sgbm_score = score_disparity(
            compute(rendered.left, rendered.right, sgbm()),
            rendered.disparity,
            occluded=rendered.occluded,
        )
        self.assertGreater(sgbm_score.density, bm_score.density + 0.1)

    def test_a_flat_surface_defeats_both_matchers(self):
        """No texture means no evidence, and no algorithm can invent it."""
        rendered = scene("textureless")
        for config in (bm(), sgbm()):
            regions = region_scores(compute(rendered.left, rendered.right, config), rendered)
            self.assertGreater(regions["flat block"][1], 40.0, config.algorithm)
            self.assertLess(regions["textured block"][1], 10.0, config.algorithm)


class PostProcessingTests(unittest.TestCase):
    def test_consistency_checking_removes_pixels(self):
        rendered = scene("occlusion")
        raw = compute(rendered.left, rendered.right, sgbm())
        checked = left_right_check(rendered.left, rendered.right, sgbm())
        self.assertLess(int((checked > 0).sum()), int((raw > 0).sum()))

    def test_consistency_checking_targets_occluded_pixels(self):
        """Among pixels that got an answer, occluded ones are dropped more often.

        The rate has to be conditioned on the raw map having answered at all.
        Measured over every pixel it runs the other way, and misleadingly so:
        the matcher already declines on most occluded pixels, so there is
        little left there for the check to remove.
        """
        rendered = scene("occlusion")
        raw = compute(rendered.left, rendered.right, sgbm())
        checked = left_right_check(rendered.left, rendered.right, sgbm())
        answered = raw > 0
        removed = answered & (checked == 0)
        occluded_rate = float(
            removed[answered & rendered.occluded].mean()
            if (answered & rendered.occluded).any()
            else 0.0
        )
        visible_rate = float(removed[answered & rendered.matchable].mean())
        self.assertGreater(occluded_rate, visible_rate)

    def test_the_wls_filter_runs_and_keeps_accuracy(self):
        rendered = scene("staircase")
        filtered, raw = compute_filtered(rendered.left, rendered.right, sgbm())
        self.assertEqual(filtered.shape, raw.shape)
        score = score_disparity(filtered, rendered.disparity, occluded=rendered.occluded)
        self.assertLess(score.bad_2, 10.0)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


class MetricTests(unittest.TestCase):
    def test_a_perfect_estimate_scores_zero(self):
        truth = np.full((50, 50), 20.0, dtype=np.float32)
        score = score_disparity(truth, truth)
        self.assertEqual(score.bad_2, 0.0)
        self.assertEqual(score.density, 1.0)
        self.assertEqual(score.mae, 0.0)

    def test_a_known_error_is_measured(self):
        truth = np.full((50, 50), 20.0, dtype=np.float32)
        score = score_disparity(truth + 3.0, truth)
        self.assertEqual(score.bad_2, 100.0)
        self.assertEqual(score.bad_4, 0.0)
        self.assertAlmostEqual(score.mae, 3.0, places=4)

    def test_unanswered_pixels_lower_density_not_accuracy(self):
        """Declining to answer is a coverage failure, not an accuracy one."""
        truth = np.full((50, 50), 20.0, dtype=np.float32)
        estimate = truth.copy()
        estimate[:25] = 0.0
        score = score_disparity(estimate, truth)
        self.assertAlmostEqual(score.density, 0.5, places=4)
        self.assertEqual(score.bad_2, 0.0)

    def test_occluded_pixels_are_excluded_when_asked(self):
        truth = np.full((50, 50), 20.0, dtype=np.float32)
        estimate = truth.copy()
        occluded = np.zeros((50, 50), dtype=bool)
        occluded[:25] = True
        estimate[:25] = 99.0  # hopelessly wrong, but unmatchable anyway
        with_mask = score_disparity(estimate, truth, occluded=occluded)
        without = score_disparity(estimate, truth)
        self.assertEqual(with_mask.bad_2, 0.0)
        self.assertGreater(without.bad_2, 40.0)
        self.assertGreater(with_mask.bad_2_all, with_mask.bad_2)

    def test_an_empty_estimate_scores_as_total_failure(self):
        truth = np.full((20, 20), 10.0, dtype=np.float32)
        score = score_disparity(np.zeros_like(truth), truth)
        self.assertEqual(score.density, 0.0)
        self.assertEqual(score.bad_2, 100.0)

    def test_mismatched_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            score_disparity(np.zeros((5, 5)), np.zeros((6, 6)))

    def test_depth_error_is_measured_in_metres(self):
        unit = rig()
        truth = np.full((40, 40), 30.0, dtype=np.float32)
        estimate = np.full((40, 40), 31.0, dtype=np.float32)
        result = score_depth(estimate, truth, unit)
        expected = abs(
            unit.focal_times_baseline / 31.0 - unit.focal_times_baseline / 30.0
        )
        self.assertAlmostEqual(result.median, expected, places=4)

    def test_depth_error_grows_with_distance_for_the_same_disparity_error(self):
        """The reciprocal relation, visible in the metric itself."""
        unit = rig()
        results = []
        for disparity in (60.0, 10.0):  # near, then far
            truth = np.full((40, 40), disparity, dtype=np.float32)
            results.append(score_depth(truth + 1.0, truth, unit).median)
        self.assertGreater(results[1], results[0] * 10)

    def test_error_by_distance_returns_bands(self):
        rendered = scene("staircase")
        disparity = compute(rendered.left, rendered.right, sgbm())
        bands = depth_error_by_distance(
            disparity, rendered.disparity, rendered.rig, occluded=rendered.occluded
        )
        self.assertGreater(len(bands), 2)
        self.assertTrue(all(count > 0 for _, _, _, count in bands))

    def test_region_scores_name_each_surface(self):
        rendered = scene("textureless")
        disparity = compute(rendered.left, rendered.right, sgbm())
        regions = region_scores(disparity, rendered)
        self.assertIn("flat block", regions)
        self.assertIn("textured block", regions)


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------


class ColorizeTests(unittest.TestCase):
    def test_unmatched_pixels_are_drawn_neutrally(self):
        """"No answer" and "far away" must not look the same."""
        disparity = np.zeros((20, 20), dtype=np.float32)
        disparity[5:15, 5:15] = 30.0
        coloured = colorize_disparity(disparity)
        self.assertEqual(tuple(int(v) for v in coloured[0, 0]), (40, 40, 44))
        self.assertNotEqual(tuple(int(v) for v in coloured[10, 10]), (40, 40, 44))

    def test_an_empty_map_does_not_crash(self):
        coloured = colorize_disparity(np.zeros((10, 10), dtype=np.float32))
        self.assertEqual(coloured.shape, (10, 10, 3))

    def test_a_fixed_range_makes_maps_comparable(self):
        first = np.full((10, 10), 20.0, dtype=np.float32)
        second = np.full((10, 10), 40.0, dtype=np.float32)
        auto_first = colorize_disparity(first)
        auto_second = colorize_disparity(second)
        self.assertTrue(np.array_equal(auto_first, auto_second))  # both auto-scale flat
        fixed_first = colorize_disparity(first, low=0, high=60)
        fixed_second = colorize_disparity(second, low=0, high=60)
        self.assertFalse(np.array_equal(fixed_first, fixed_second))

    def test_unknown_colormap_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            colorize_disparity(np.ones((5, 5), dtype=np.float32), colormap="rainbow6")

    def test_depth_colouring_handles_an_empty_map(self):
        self.assertEqual(colorize_depth(np.zeros((8, 8), dtype=np.float32)).shape, (8, 8, 3))

    def test_error_map_separates_unanswered_from_correct(self):
        truth = np.full((10, 10), 20.0, dtype=np.float32)
        estimate = truth.copy()
        estimate[:5] = 0.0
        coloured = error_map(estimate, truth)
        self.assertEqual(tuple(int(v) for v in coloured[0, 0]), (40, 40, 44))
        self.assertNotEqual(tuple(int(v) for v in coloured[9, 9]), (40, 40, 44))

    def test_label_and_scale_bar_do_not_change_the_size(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(label(image, "hello").shape, image.shape)
        self.assertEqual(scale_bar(image, 0.0, 10.0).shape, image.shape)

    def test_grid_tiles_panels(self):
        panels = [np.zeros((40, 60, 3), dtype=np.uint8) for _ in range(3)]
        self.assertEqual(grid(panels, columns=2).shape, (80, 120, 3))

    def test_grid_of_nothing_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            grid([])


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


class ArgumentTests(unittest.TestCase):
    def test_no_input_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            resolve_config(build_parser().parse_args([]))

    def test_a_pair_needs_both_halves(self):
        with self.assertRaises(ConfigurationError):
            resolve_config(build_parser().parse_args(["--left", "a.png"]))

    def test_pair_and_synthetic_together_are_rejected(self):
        args = build_parser().parse_args(
            ["--left", "a.png", "--right", "b.png", "--synthetic", "staircase"]
        )
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_missing_images_are_reported(self):
        args = build_parser().parse_args(["--left", "nope.png", "--right", "nope2.png"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_missing_rig_file_is_reported(self):
        args = build_parser().parse_args(["--synthetic", "staircase", "--rig", "nope.json"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_defaults(self):
        args = build_parser().parse_args(["--synthetic", "staircase"])
        self.assertEqual(args.algorithm, "sgbm")
        self.assertEqual(args.num_disparities, 96)
        self.assertAlmostEqual(args.baseline, 0.12)

    def test_images_of_different_sizes_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            left = Path(folder) / "l.png"
            right = Path(folder) / "r.png"
            cv2.imwrite(str(left), np.zeros((40, 40, 3), dtype=np.uint8))
            cv2.imwrite(str(right), np.zeros((60, 60, 3), dtype=np.uint8))
            config = resolve_config(
                build_parser().parse_args(["--left", str(left), "--right", str(right)])
            )
            with self.assertRaises(MediaError):
                load_pair(config)


class EndToEndTests(unittest.TestCase):
    def test_synthetic_run_writes_images_and_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "report.json"
            with quiet() as output:
                code = main(
                    ["--synthetic", "staircase", "--out", folder,
                     "--results", str(report), "--quiet"]
                )
            self.assertEqual(code, 0)
            for name in ("left.png", "right.png", "disparity.png", "depth.png", "summary.png"):
                self.assertTrue((Path(folder) / name).exists(), name)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertLess(data["disparity"]["bad_2_percent"], 10.0)
            self.assertGreater(data["disparity"]["density"], 0.7)

    def test_the_report_explains_the_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            with quiet() as output:
                main(["--synthetic", "staircase", "--no-images"])
            text = output.getvalue()
            self.assertIn("Depth resolution", text)
            self.assertIn("mm/px at 1 m", text)

    def test_a_point_cloud_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            ply = Path(folder) / "cloud.ply"
            with quiet():
                main(["--synthetic", "staircase", "--no-images", "--ply", str(ply), "--quiet"])
            self.assertTrue(ply.exists())
            self.assertIn("element vertex", ply.read_text(encoding="utf-8")[:200])

    def test_a_pair_on_disk_round_trips(self):
        rendered = scene("staircase")
        with tempfile.TemporaryDirectory() as folder:
            left = Path(folder) / "left.png"
            right = Path(folder) / "right.png"
            rig_path = Path(folder) / "rig.json"
            cv2.imwrite(str(left), rendered.left)
            cv2.imwrite(str(right), rendered.right)
            rendered.rig.save(rig_path)
            with quiet() as output:
                code = main(
                    ["--left", str(left), "--right", str(right),
                     "--rig", str(rig_path), "--no-images"]
                )
            self.assertEqual(code, 0)
            self.assertIn("matched", output.getvalue())

    def test_a_corrupt_image_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            left = Path(folder) / "l.png"
            right = Path(folder) / "r.png"
            left.write_bytes(b"not an image")
            right.write_bytes(b"not an image")
            with quiet() as output:
                self.assertEqual(
                    main(["--left", str(left), "--right", str(right), "--no-images"]), 2
                )
            self.assertIn("could not read", output.getvalue())

    def test_both_algorithms_run_from_the_cli(self):
        for algorithm, block in (("bm", "15"), ("sgbm", "7")):
            with quiet() as output:
                code = main(
                    ["--synthetic", "staircase", "--algorithm", algorithm,
                     "--block-size", block, "--no-images"]
                )
            self.assertEqual(code, 0, algorithm)
            self.assertIn("against ground truth", output.getvalue())


if __name__ == "__main__":
    unittest.main()
