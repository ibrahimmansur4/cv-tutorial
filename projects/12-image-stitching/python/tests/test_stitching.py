"""Tests for the panorama stitcher.

Every fixture is rendered by the project from a known camera, so each test has
the exact homography to check an estimate against.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src import synth
from src.app import build_parser, collect_paths, main, resolve_config
from src.blend import (
    MODES,
    apply_gains,
    blend,
    blend_feather,
    blend_multiband,
    blend_overwrite,
    compensate_gain,
    distance_weights,
    seam_strength,
)
from src.errors import CompositionError, ConfigurationError, MatchError, MediaError
from src.features import (
    DETECTORS,
    Correspondences,
    Matcher,
    build_detector,
    detect,
    draw_correspondences,
    is_binary,
    match_images,
)
from src.homography import (
    chain,
    corner_error,
    estimate,
    is_plausible,
    normalise,
    overlap_ratio,
    require,
    transform_points,
    warped_corners,
)
from src.stitch import (
    Panorama,
    StitchConfig,
    canvas_bounds,
    fidelity,
    overlap_error,
    reference_panorama,
    sequential_homographies,
    stitch,
    warp_all,
)


@contextlib.contextmanager
def quiet():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        yield buffer


def views(kind: str = "rotating", count: int = 3, **kwargs):
    return synth.build_views(kind, count=count, **kwargs)


def pairs_from(points_a, points_b):
    source = np.asarray(points_a, dtype=np.float32)
    target = np.asarray(points_b, dtype=np.float32)
    return Correspondences(source, target, np.zeros(len(source), dtype=np.float32))


# --------------------------------------------------------------------------
# Scene synthesis
# --------------------------------------------------------------------------


class SynthTests(unittest.TestCase):
    def test_views_have_the_requested_size(self):
        view_set = views(count=3)
        self.assertEqual(view_set.views[0].image.shape[:2], (480, 640))

    def test_views_are_feature_rich(self):
        """A flat render would still yield keypoints and pass a smoke test."""
        image = views(count=2).views[0].image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.assertGreater(float(gray.std()), 30.0)

    def test_consecutive_views_overlap(self):
        view_set = views(count=3)
        height, width = view_set.views[0].image.shape[:2]
        self.assertGreater(overlap_ratio(width, height, view_set.true_homography(0, 1)), 0.4)

    def test_true_homography_is_normalised(self):
        matrix = views(count=3).true_homography(0, 1)
        self.assertAlmostEqual(float(matrix[2, 2]), 1.0, places=9)

    def test_true_homography_composes(self):
        """H(0->2) must equal H(1->2) composed with H(0->1), or the truth lies."""
        view_set = views(count=3)
        direct = view_set.true_homography(0, 2)
        composed = normalise(view_set.true_homography(1, 2) @ view_set.true_homography(0, 1))
        self.assertTrue(np.allclose(direct, composed, atol=1e-8))

    def test_identity_homography_for_a_view_with_itself(self):
        self.assertTrue(np.allclose(views(count=2).true_homography(1, 1), np.eye(3), atol=1e-9))

    def test_every_scene_kind_renders(self):
        for kind in synth.SCENES:
            self.assertEqual(len(views(kind, count=3)), 3)

    def test_unknown_scene_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            views("spiral", count=3)

    def test_a_single_view_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            views(count=1)

    def test_exposure_changes_brightness_between_views(self):
        plain = views(count=3)
        varied = views(count=3, exposure=0.4)
        plain_means = [float(view.image.mean()) for view in plain.views]
        varied_means = [float(view.image.mean()) for view in varied.views]
        self.assertLess(float(np.std(plain_means)), float(np.std(varied_means)))

    def test_noise_is_reproducible(self):
        first = views(count=2, noise=10.0)
        second = views(count=2, noise=10.0)
        self.assertTrue(np.array_equal(first.views[0].image, second.views[0].image))


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


class FeatureTests(unittest.TestCase):
    def test_orb_is_binary_and_sift_is_not(self):
        self.assertTrue(is_binary(build_detector("orb")))
        self.assertFalse(is_binary(build_detector("sift")))

    def test_every_named_detector_builds(self):
        for name in DETECTORS:
            self.assertIsNotNone(build_detector(name, features=500))

    def test_unknown_detector_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            build_detector("magic")

    def test_zero_budget_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            build_detector("orb", features=0)

    def test_detection_finds_features(self):
        found = detect(build_detector("orb"), views(count=2).views[0].image)
        self.assertGreater(len(found), 200)
        self.assertTrue(found.usable)

    def test_detection_on_an_empty_image_is_safe(self):
        found = detect(build_detector("orb"), np.zeros((0, 0), dtype=np.uint8))
        self.assertEqual(len(found), 0)
        self.assertFalse(found.usable)

    def test_matching_overlapping_views(self):
        view_set = views(count=2)
        matches, _, _ = match_images(view_set.views[0].image, view_set.views[1].image)
        self.assertGreater(len(matches), 100)

    def test_cross_check_keeps_most_matches(self):
        """A cross-check that collapses the set is inverted, not strict."""
        view_set = views(count=2)
        detector = build_detector("orb")
        first = detect(detector, view_set.views[0].image)
        second = detect(detector, view_set.views[1].image)
        checked = len(Matcher(cross_check=True).match(first, second))
        plain = len(Matcher(cross_check=False).match(first, second))
        self.assertGreater(checked, 0.5 * plain)
        self.assertLessEqual(checked, plain)

    def test_a_stricter_ratio_keeps_fewer(self):
        view_set = views(count=2)
        detector = build_detector("orb")
        first = detect(detector, view_set.views[0].image)
        second = detect(detector, view_set.views[1].image)
        self.assertLess(
            len(Matcher(ratio=0.5).match(first, second)),
            len(Matcher(ratio=0.95).match(first, second)),
        )

    def test_flann_also_matches(self):
        view_set = views(count=2)
        matches, _, _ = match_images(
            view_set.views[0].image, view_set.views[1].image,
            detector="sift", matcher="flann",
        )
        self.assertGreater(len(matches), 100)

    def test_unknown_matcher_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            Matcher(kind="telepathy")

    def test_invalid_ratio_is_rejected(self):
        for bad in (0.0, -0.5, 1.5):
            with self.assertRaises(ConfigurationError):
                Matcher(ratio=bad)

    def test_match_figure_is_drawn(self):
        view_set = views(count=2)
        matches, _, _ = match_images(view_set.views[0].image, view_set.views[1].image)
        figure = draw_correspondences(view_set.views[0].image, view_set.views[1].image, matches)
        self.assertEqual(figure.shape[1], view_set.views[0].image.shape[1] * 2)


# --------------------------------------------------------------------------
# Homography
# --------------------------------------------------------------------------


class HomographyMathTests(unittest.TestCase):
    def test_normalise_scales_the_bottom_right_to_one(self):
        self.assertAlmostEqual(float(normalise(np.eye(3) * 5.0)[2, 2]), 1.0, places=9)

    def test_normalisation_does_not_change_the_mapping(self):
        """A homography is defined up to scale, so scaling must be invisible."""
        matrix = np.array([[2.0, 0.1, 30.0], [0.0, 2.0, 10.0], [0.0, 0.0, 2.0]])
        points = np.array([[0.0, 0.0], [100.0, 50.0]])
        self.assertTrue(
            np.allclose(
                transform_points(points, matrix),
                transform_points(points, normalise(matrix)),
                atol=1e-9,
            )
        )

    def test_identity_moves_nothing(self):
        points = np.array([[10.0, 20.0], [30.0, 40.0]])
        self.assertTrue(np.allclose(transform_points(points, np.eye(3)), points))

    def test_transforming_no_points_is_safe(self):
        self.assertEqual(len(transform_points(np.zeros((0, 2)), np.eye(3))), 0)

    def test_chaining_composes_in_order(self):
        first = np.array([[1.0, 0, 10.0], [0, 1, 0], [0, 0, 1]])
        second = np.array([[1.0, 0, 5.0], [0, 1, 0], [0, 0, 1]])
        self.assertAlmostEqual(float(chain([first, second])[0, 2]), 15.0, places=9)

    def test_plausibility_accepts_a_modest_transform(self):
        self.assertTrue(is_plausible(np.array([[1.1, 0.05, 40.0], [0, 1.0, 5.0], [0, 0, 1.0]])))

    def test_plausibility_rejects_a_reflection(self):
        """A mirrored view is not something a camera can produce."""
        self.assertFalse(is_plausible(np.diag([-1.0, 1.0, 1.0])))

    def test_plausibility_rejects_a_huge_scale(self):
        self.assertFalse(is_plausible(np.diag([50.0, 50.0, 1.0])))

    def test_plausibility_rejects_a_collapse(self):
        self.assertFalse(is_plausible(np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 0, 1.0]])))

    def test_plausibility_rejects_non_finite(self):
        self.assertFalse(is_plausible(np.full((3, 3), np.nan)))

    def test_warped_corners_of_identity(self):
        corners = warped_corners(100, 50, np.eye(3))
        self.assertTrue(np.allclose(corners[2], [100.0, 50.0]))

    def test_overlap_of_an_image_with_itself_is_one(self):
        self.assertAlmostEqual(overlap_ratio(100, 100, np.eye(3)), 1.0, places=3)

    def test_overlap_falls_as_the_image_is_shifted(self):
        shift = np.array([[1.0, 0, 50.0], [0, 1, 0], [0, 0, 1]])
        self.assertAlmostEqual(overlap_ratio(100, 100, shift), 0.5, places=2)

    def test_corner_error_of_a_perfect_estimate_is_zero(self):
        matrix = np.array([[1.0, 0.02, 30.0], [0, 1.0, 5.0], [0, 0, 1.0]])
        self.assertAlmostEqual(corner_error(matrix, matrix, 640, 480), 0.0, places=9)

    def test_corner_error_measures_pixels(self):
        truth = np.eye(3)
        shifted = np.array([[1.0, 0, 7.0], [0, 1, 0], [0, 0, 1]])
        self.assertAlmostEqual(corner_error(shifted, truth, 640, 480), 7.0, places=6)


class HomographyFitTests(unittest.TestCase):
    def test_a_known_transform_is_recovered(self):
        truth = np.array([[1.0, 0.03, 25.0], [0.01, 1.0, -8.0], [0.0, 0.0, 1.0]])
        generator = np.random.default_rng(0)
        source = generator.uniform(0, 500, (60, 2))
        target = transform_points(source, truth)
        fit = estimate(pairs_from(source, target))
        self.assertTrue(fit.ok)
        self.assertLess(corner_error(fit.matrix, truth, 500, 500), 0.01)

    def test_too_few_points_fails_cleanly(self):
        fit = estimate(pairs_from(np.zeros((3, 2)), np.zeros((3, 2))))
        self.assertFalse(fit.ok)
        self.assertIn("four", fit.reason)

    def test_outliers_are_rejected(self):
        """The reason RANSAC is here rather than least squares."""
        truth = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        generator = np.random.default_rng(1)
        source = generator.uniform(0, 500, (100, 2))
        target = transform_points(source, truth)
        target[:25] = generator.uniform(0, 500, (25, 2))  # a quarter are wrong
        fit = estimate(pairs_from(source, target))
        self.assertTrue(fit.ok)
        self.assertLess(corner_error(fit.matrix, truth, 500, 500), 1.0)
        self.assertLess(fit.inlier_count, 100)

    def test_least_squares_is_wrecked_by_the_same_outliers(self):
        truth = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        generator = np.random.default_rng(1)
        source = generator.uniform(0, 500, (100, 2))
        target = transform_points(source, truth)
        target[:25] = generator.uniform(0, 500, (25, 2))
        plain = estimate(pairs_from(source, target), method="none")
        self.assertGreater(corner_error(plain.matrix, truth, 500, 500), 5.0)

    def test_residual_is_small_for_a_clean_fit(self):
        truth = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]])
        generator = np.random.default_rng(2)
        source = generator.uniform(0, 400, (50, 2))
        fit = estimate(pairs_from(source, transform_points(source, truth)))
        self.assertLess(fit.residual, 0.01)

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            estimate(pairs_from(np.zeros((10, 2)), np.zeros((10, 2))), method="magic")

    def test_require_raises_with_a_useful_message(self):
        fit = estimate(pairs_from(np.zeros((3, 2)), np.zeros((3, 2))))
        with self.assertRaises(MatchError):
            require(fit)

    def test_real_views_are_matched_accurately(self):
        for kind in ("rotating", "planar"):
            view_set = views(kind, count=2)
            matches, _, _ = match_images(
                view_set.views[0].image, view_set.views[1].image, detector="sift"
            )
            fit = estimate(matches)
            height, width = view_set.views[0].image.shape[:2]
            error = corner_error(fit.matrix, view_set.true_homography(0, 1), width, height)
            self.assertLess(error, 2.0, kind)


# --------------------------------------------------------------------------
# Blending
# --------------------------------------------------------------------------


def two_patches(width: int = 200, height: int = 100):
    left = np.full((height, width, 3), 80, dtype=np.uint8)
    right = np.full((height, width, 3), 160, dtype=np.uint8)
    left_mask = np.zeros((height, width), dtype=np.uint8)
    right_mask = np.zeros((height, width), dtype=np.uint8)
    left_mask[:, : int(width * 0.6)] = 255
    right_mask[:, int(width * 0.4) :] = 255
    return [left, right], [left_mask, right_mask]


class BlendTests(unittest.TestCase):
    def test_distance_weights_rise_from_the_border_inwards(self):
        """The fade a feathered blend needs: least influence where data runs out.

        The edge pixel is not exactly zero -- the distance transform reports 1
        for a pixel next to the background, not 0 -- so the property to check is
        that it is near zero and far below the centre.
        """
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[5:45, 5:45] = 255
        weights = distance_weights(mask)
        self.assertEqual(float(weights[0, 0]), 0.0)  # outside the mask entirely
        self.assertLess(float(weights[5, 5]), 0.1)
        self.assertGreater(float(weights[25, 25]), 0.5)

    def test_distance_weights_of_an_empty_mask(self):
        self.assertEqual(float(distance_weights(np.zeros((10, 10), np.uint8)).max()), 0.0)

    def test_every_mode_produces_the_right_shape(self):
        images, masks = two_patches()
        for mode in MODES:
            result = blend(images, masks, mode=mode)
            self.assertEqual(result.shape, images[0].shape, mode)

    def test_unknown_mode_is_rejected(self):
        images, masks = two_patches()
        with self.assertRaises(ConfigurationError):
            blend(images, masks, mode="magic")

    def test_blending_nothing_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            blend([], [])

    def test_a_single_image_passes_through(self):
        images, masks = two_patches()
        self.assertTrue(np.array_equal(blend(images[:1], masks[:1]), images[0]))

    def test_overwrite_lets_the_last_image_win(self):
        images, masks = two_patches()
        result = blend_overwrite(images, masks)
        self.assertEqual(int(result[50, 150, 0]), 160)

    def test_feather_produces_intermediate_values_in_the_overlap(self):
        """The point of feathering: no hard step where the images meet."""
        images, masks = two_patches()
        result = blend_feather(images, masks)
        middle = int(result[50, 100, 0])
        self.assertGreater(middle, 80)
        self.assertLess(middle, 160)

    def test_multiband_also_avoids_a_hard_step(self):
        images, masks = two_patches()
        result = blend_multiband(images, masks)
        middle = int(result[50, 100, 0])
        self.assertGreater(middle, 80)
        self.assertLess(middle, 160)

    def test_multiband_falls_back_on_a_tiny_canvas(self):
        """A pyramid deeper than the image cannot be built."""
        images = [np.full((6, 6, 3), 90, np.uint8), np.full((6, 6, 3), 150, np.uint8)]
        masks = [np.full((6, 6), 255, np.uint8), np.full((6, 6), 255, np.uint8)]
        self.assertEqual(blend_multiband(images, masks).shape, (6, 6, 3))

    def test_uncovered_pixels_stay_black(self):
        images, masks = two_patches()
        for mask in masks:
            mask[:10, :] = 0
        result = blend(images, masks, mode="multiband")
        self.assertEqual(int(result[0, 0].sum()), 0)

    def test_gain_compensation_equalises_a_known_difference(self):
        images, masks = two_patches()
        bright = [images[0], np.clip(images[1].astype(np.float32) * 2.0, 0, 255).astype(np.uint8)]
        gains = compensate_gain(bright, masks)
        corrected = apply_gains(bright, gains)
        overlap = (masks[0] > 0) & (masks[1] > 0)
        first = float(cv2.cvtColor(corrected[0], cv2.COLOR_BGR2GRAY)[overlap].mean())
        second = float(cv2.cvtColor(corrected[1], cv2.COLOR_BGR2GRAY)[overlap].mean())
        self.assertLess(abs(first - second), 6.0)

    def test_gain_compensation_leaves_matched_images_alone(self):
        images, masks = two_patches()
        same = [images[0], images[0].copy()]
        gains = compensate_gain(same, masks)
        self.assertTrue(all(abs(gain - 1.0) < 0.05 for gain in gains))

    def test_seam_strength_needs_two_masks(self):
        images, masks = two_patches()
        self.assertEqual(seam_strength(images[0], masks[:1]), 0.0)

    def test_a_hard_paste_has_a_stronger_seam_than_a_blend(self):
        images, masks = two_patches()
        hard = seam_strength(blend(images, masks, mode="overwrite"), masks)
        soft = seam_strength(blend(images, masks, mode="feather"), masks)
        self.assertGreater(hard, soft)


# --------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------


class CanvasTests(unittest.TestCase):
    def test_identity_canvas_is_the_image_size(self):
        width, height, shift = canvas_bounds([(640, 480)], [np.eye(3)])
        self.assertEqual((width, height), (640, 480))
        self.assertTrue(np.allclose(shift, np.eye(3)))

    def test_negative_coordinates_are_shifted_into_view(self):
        """Warping pushes corners negative, and warpPerspective discards those."""
        moved = np.array([[1.0, 0, -100.0], [0, 1, -50.0], [0, 0, 1]])
        width, height, shift = canvas_bounds([(640, 480), (640, 480)], [np.eye(3), moved])
        self.assertEqual((width, height), (740, 530))
        self.assertAlmostEqual(float(shift[0, 2]), 100.0)
        self.assertAlmostEqual(float(shift[1, 2]), 50.0)

    def test_an_absurd_canvas_is_refused(self):
        huge = np.array([[5000.0, 0, 0], [0, 5000.0, 0], [0, 0, 1]])
        with self.assertRaises(CompositionError):
            canvas_bounds([(640, 480)], [huge])

    def test_a_non_finite_homography_is_refused(self):
        with self.assertRaises(CompositionError):
            canvas_bounds([(640, 480)], [np.full((3, 3), np.nan)])

    def test_no_images_is_refused(self):
        with self.assertRaises(CompositionError):
            canvas_bounds([], [])

    def test_warping_produces_a_mask_of_where_data_landed(self):
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        image[0:10, 0:10] = 0  # a genuinely black corner, not missing data
        warped, masks = warp_all([image], [np.eye(3)], 100, 100)
        self.assertEqual(int(masks[0][5, 5]), 255)
        self.assertEqual(int(warped[0][5, 5, 0]), 0)


class SequentialTests(unittest.TestCase):
    def test_the_reference_image_is_unwarped(self):
        view_set = views(count=5)
        from src.features import Matcher as FeatureMatcher

        detector = build_detector("sift")
        features = [detect(detector, image) for image in view_set.images()]
        matcher = FeatureMatcher(binary=False)
        homographies, _ = sequential_homographies(features, matcher, StitchConfig(detector="sift"))
        self.assertTrue(np.allclose(homographies[2], np.eye(3)))

    def test_an_out_of_range_reference_is_rejected(self):
        view_set = views(count=3)
        from src.features import Matcher as FeatureMatcher

        detector = build_detector("orb")
        features = [detect(detector, image) for image in view_set.images()]
        with self.assertRaises(ConfigurationError):
            sequential_homographies(
                features, FeatureMatcher(), StitchConfig(reference=9)
            )


class StitchTests(unittest.TestCase):
    def test_a_rotating_sweep_stitches(self):
        view_set = views(count=4)
        panorama = stitch(view_set.images(), StitchConfig(detector="sift"))
        self.assertEqual(panorama.used, [0, 1, 2, 3])
        self.assertEqual(panorama.skipped, [])
        self.assertGreater(panorama.size[0], 640)

    def test_a_planar_sweep_stitches(self):
        view_set = views("planar", count=4)
        panorama = stitch(view_set.images(), StitchConfig(detector="sift"))
        self.assertEqual(len(panorama.used), 4)

    def test_the_geometry_is_accurate_against_truth(self):
        view_set = views(count=4)
        images = view_set.images()
        panorama = stitch(images, StitchConfig(detector="sift"))
        for item in panorama.pairs:
            if not item.ok:
                continue
            height, width = images[item.source].shape[:2]
            error = corner_error(
                item.fit.matrix,
                view_set.true_homography(item.source, item.target),
                width,
                height,
            )
            self.assertLess(error, 2.0)

    def test_fewer_than_two_images_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            stitch([np.zeros((10, 10, 3), dtype=np.uint8)])

    def test_blank_images_are_reported_not_crashed(self):
        blanks = [np.zeros((200, 200, 3), dtype=np.uint8) for _ in range(2)]
        with self.assertRaises(MatchError) as caught:
            stitch(blanks)
        self.assertIn("no features", str(caught.exception))

    def test_unrelated_images_are_reported(self):
        first = synth.texture(320, 240, seed=1)
        second = synth.texture(320, 240, seed=777)
        with self.assertRaises(MatchError):
            stitch([first, second], StitchConfig(detector="sift"))

    def test_max_dimension_shrinks_the_inputs(self):
        view_set = views(count=3)
        panorama = stitch(view_set.images(), StitchConfig(detector="sift", max_dimension=320))
        self.assertLess(panorama.size[0], 900)

    def test_every_blend_mode_completes(self):
        view_set = views(count=3)
        for mode in MODES:
            panorama = stitch(view_set.images(), StitchConfig(detector="sift", blend_mode=mode))
            self.assertEqual(len(panorama.used), 3, mode)

    def test_overlap_error_is_small_when_a_homography_fits(self):
        view_set = views(count=3)
        images = view_set.images()
        panorama = stitch(images, StitchConfig(detector="sift"))
        width, height = panorama.size
        error = overlap_error(
            [images[i] for i in panorama.used], panorama.homographies, width, height
        )
        self.assertLess(error, 4.0)

    def test_parallax_ghosts_even_though_the_geometry_fits(self):
        """The failure a corner-error check cannot see.

        With two surfaces at different depths, RANSAC locks onto whichever
        supplies more matches and fits it well, so the geometry looks right.
        Comparing the warped images with each other shows what is really there.
        """
        good = views("rotating", count=3)
        bad = views("parallax", count=3)
        errors = []
        for view_set in (good, bad):
            images = view_set.images()
            panorama = stitch(images, StitchConfig(detector="sift"))
            width, height = panorama.size
            errors.append(
                overlap_error(
                    [images[i] for i in panorama.used], panorama.homographies, width, height
                )
            )
        self.assertGreater(errors[1], errors[0] * 4.0)

    def test_fidelity_of_a_clean_stitch_is_high(self):
        view_set = views(count=4)
        panorama = stitch(view_set.images(), StitchConfig(detector="sift"))
        truth = reference_panorama(view_set, panorama)
        _, psnr = fidelity(panorama.image, truth)
        self.assertGreater(psnr, 25.0)

    def test_exposure_compensation_measurably_helps(self):
        view_set = views(count=4, exposure=0.4)
        scores = []
        for compensate in (True, False):
            panorama = stitch(
                view_set.images(), StitchConfig(detector="sift", compensate=compensate)
            )
            truth = reference_panorama(view_set, panorama)
            scores.append(fidelity(panorama.image, truth)[1])
        self.assertGreater(scores[0], scores[1] + 3.0)

    def test_fidelity_needs_matching_shapes(self):
        with self.assertRaises(CompositionError):
            fidelity(np.zeros((10, 10, 3), np.uint8), np.zeros((20, 20, 3), np.uint8))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


class ArgumentTests(unittest.TestCase):
    def test_no_source_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            resolve_config(build_parser().parse_args([]))

    def test_two_sources_are_rejected(self):
        args = build_parser().parse_args(["--dir", ".", "--synthetic", "rotating"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_one_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.png"
            cv2.imwrite(str(path), np.zeros((10, 10, 3), dtype=np.uint8))
            args = build_parser().parse_args([str(path)])
            with self.assertRaises(ConfigurationError):
                resolve_config(args)

    def test_missing_image_is_reported(self):
        args = build_parser().parse_args(["nope.png", "nope2.png"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_directory_must_exist(self):
        args = build_parser().parse_args(["--dir", "nowhere"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_directory_images_are_sorted(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("c.png", "a.png", "b.png"):
                cv2.imwrite(str(Path(folder) / name), np.zeros((10, 10, 3), dtype=np.uint8))
            args = build_parser().parse_args(["--dir", folder])
            self.assertEqual([path.name for path in collect_paths(args)], ["a.png", "b.png", "c.png"])

    def test_defaults(self):
        args = build_parser().parse_args(["--synthetic", "rotating"])
        self.assertEqual(args.detector, "sift")
        self.assertEqual(args.blend_mode, "multiband")
        self.assertTrue(args.compensate)


class EndToEndTests(unittest.TestCase):
    def test_synthetic_run_writes_a_panorama_and_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "panorama.jpg"
            report = Path(folder) / "report.json"
            with quiet() as output:
                code = main(
                    ["--synthetic", "rotating", "--count", "4",
                     "--out", str(out), "--results", str(report), "--quiet"]
                )
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["images"], 4)
            self.assertLess(data["corner_error_px"], 2.0)

    def test_match_figure_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            figure = Path(folder) / "matches.png"
            with quiet():
                main(
                    ["--synthetic", "rotating", "--count", "2",
                     "--out", str(Path(folder) / "p.jpg"),
                     "--save-matches", str(figure), "--quiet"]
                )
            self.assertTrue(figure.exists())

    def test_stitching_from_files_on_disk(self):
        view_set = views(count=3)
        with tempfile.TemporaryDirectory() as folder:
            for index, image in enumerate(view_set.images()):
                cv2.imwrite(str(Path(folder) / f"view-{index:02d}.png"), image)
            out = Path(folder) / "panorama.jpg"
            with quiet() as output:
                code = main(["--dir", folder, "--out", str(out), "--detector", "sift"])
            self.assertEqual(code, 0)
            self.assertIn("Stitched 3", output.getvalue())
            self.assertTrue(out.exists())

    def test_a_corrupt_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a.png", "b.png"):
                (Path(folder) / name).write_bytes(b"not an image")
            with quiet() as output:
                self.assertEqual(main(["--dir", folder]), 2)
            self.assertIn("could not read", output.getvalue())

    def test_unrelated_images_exit_with_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "a.png"), synth.texture(320, 240, seed=1))
            cv2.imwrite(str(Path(folder) / "b.png"), synth.texture(320, 240, seed=999))
            with quiet() as output:
                self.assertEqual(main(["--dir", folder, "--detector", "sift"]), 2)
            self.assertIn("error", output.getvalue())


if __name__ == "__main__":
    unittest.main()
