"""Tests for the monocular visual-odometry pipeline.

Every fixture is rendered by the project, so each test has an exact camera pose
to check against rather than an eyeballed trajectory.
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
from src.app import (
    FpsMeter,
    build_parser,
    main,
    parse_size,
    resolve_camera,
    resolve_config,
)
from src.camera import (
    Camera,
    invert_pose,
    look_at,
    orthonormalise,
    pose_matrix,
    rotation_angle,
)
from src.errors import CalibrationError, ConfigurationError
from src.features import Matcher, build_detector, detect, is_binary
from src.odometry import OdometryConfig, SparseMap, VisualOdometry, run_sequence
from src.pose import (
    estimate_relative_pose,
    homography_support,
    median_parallax,
    relative_scale,
    shared_features,
    triangulate,
)
from src.render import Viewport, draw_frame_overlay, draw_map, side_by_side
from src.trajectory import (
    Trajectory,
    align_positions,
    evaluate,
    quaternion_from_matrix,
    umeyama,
)

RESOLUTION = (640, 480)


@contextlib.contextmanager
def quiet():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        yield buffer


def camera() -> Camera:
    return Camera.from_fov(RESOLUTION[0], RESOLUTION[1], 60.0)


def sequence(path: str = "curved", frames: int = 12, **kwargs):
    return synth.build_sequence(path=path, frames=frames, camera=camera(), **kwargs)


# --------------------------------------------------------------------------
# Camera and poses
# --------------------------------------------------------------------------


class CameraTests(unittest.TestCase):
    def test_intrinsic_matrix_layout(self):
        cam = Camera(fx=500.0, fy=510.0, cx=320.0, cy=240.0, width=640, height=480)
        matrix = cam.matrix
        self.assertEqual(matrix[0, 0], 500.0)
        self.assertEqual(matrix[1, 1], 510.0)
        self.assertEqual(matrix[0, 2], 320.0)
        self.assertEqual(matrix[2, 2], 1.0)

    def test_focal_from_field_of_view_round_trips(self):
        cam = Camera.from_fov(640, 480, 60.0)
        self.assertAlmostEqual(cam.horizontal_fov, 60.0, places=6)

    def test_wider_field_of_view_means_shorter_focal_length(self):
        self.assertLess(Camera.from_fov(640, 480, 90.0).fx, Camera.from_fov(640, 480, 45.0).fx)

    def test_impossible_field_of_view_is_rejected(self):
        for degrees in (0.0, 180.0, 200.0):
            with self.assertRaises(CalibrationError):
                Camera.from_fov(640, 480, degrees)

    def test_non_positive_focal_length_is_rejected(self):
        with self.assertRaises(CalibrationError):
            Camera(fx=0.0, fy=500.0, cx=1.0, cy=1.0, width=10, height=10)

    def test_scaling_moves_the_principal_point_too(self):
        """Forgetting the principal point bends a trajectory for no reason."""
        half = camera().scaled(0.5)
        self.assertAlmostEqual(half.cx, camera().cx / 2.0)
        self.assertAlmostEqual(half.cy, camera().cy / 2.0)
        self.assertAlmostEqual(half.fx, camera().fx / 2.0)

    def test_scaling_preserves_the_field_of_view(self):
        self.assertAlmostEqual(camera().scaled(0.5).horizontal_fov, camera().horizontal_fov, places=4)

    def test_calibration_round_trips_through_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            camera().save(path)
            self.assertEqual(Camera.load(path).as_dict(), camera().as_dict())

    def test_missing_calibration_field_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text(json.dumps({"fx": 1.0}), encoding="utf-8")
            with self.assertRaises(CalibrationError) as caught:
                Camera.load(path)
            self.assertIn("missing", str(caught.exception))

    def test_malformed_calibration_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(CalibrationError):
                Camera.load(path)


class PoseMathTests(unittest.TestCase):
    def test_inverting_a_pose_undoes_it(self):
        pose = look_at(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 10.0]))
        self.assertTrue(np.allclose(pose @ invert_pose(pose), np.eye(4), atol=1e-9))

    def test_inverse_uses_the_transpose_not_a_solve(self):
        pose = look_at(np.array([1.0, -2.0, 0.5]), np.array([3.0, 0.0, 9.0]))
        self.assertTrue(np.allclose(invert_pose(pose), np.linalg.inv(pose), atol=1e-9))

    def test_orthonormalise_repairs_drift(self):
        drifted = np.eye(3) + 1e-3 * np.random.default_rng(0).normal(size=(3, 3))
        fixed = orthonormalise(drifted)
        self.assertAlmostEqual(float(np.linalg.det(fixed)), 1.0, places=9)
        self.assertTrue(np.allclose(fixed @ fixed.T, np.eye(3), atol=1e-9))

    def test_orthonormalise_rejects_reflections(self):
        """A reflection has determinant -1 and is not a rotation."""
        reflection = np.diag([1.0, 1.0, -1.0])
        self.assertAlmostEqual(float(np.linalg.det(orthonormalise(reflection))), 1.0, places=9)

    def test_rotation_angle_of_identity_is_zero(self):
        self.assertAlmostEqual(rotation_angle(np.eye(3)), 0.0, places=9)

    def test_rotation_angle_of_a_known_turn(self):
        angle = math.radians(30.0)
        turn = np.array(
            [[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
        )
        self.assertAlmostEqual(rotation_angle(turn), 30.0, places=6)

    def test_look_at_places_the_camera_where_asked(self):
        eye = np.array([1.0, 2.0, 3.0])
        pose = look_at(eye, np.array([1.0, 2.0, 9.0]))
        self.assertTrue(np.allclose(pose[:3, 3], eye))

    def test_look_at_points_the_z_axis_at_the_target(self):
        """The CV convention: +z is forward along the optical axis."""
        pose = look_at(np.zeros(3), np.array([0.0, 0.0, 5.0]))
        self.assertTrue(np.allclose(pose[:3, 2], [0.0, 0.0, 1.0], atol=1e-9))

    def test_look_at_rejects_a_zero_length_view(self):
        with self.assertRaises(ConfigurationError):
            look_at(np.zeros(3), np.zeros(3))

    def test_quaternion_round_trips(self):
        for target in ([0, 0, 5], [3, 1, 4], [-2, 0.5, 1]):
            pose = look_at(np.zeros(3), np.array(target, dtype=float))
            qx, qy, qz, qw = quaternion_from_matrix(pose[:3, :3])
            self.assertAlmostEqual(qx * qx + qy * qy + qz * qz + qw * qw, 1.0, places=9)

    def test_quaternion_handles_a_half_turn(self):
        """The branch that exists because the naive formula cancels here."""
        half_turn = np.diag([1.0, -1.0, -1.0])
        qx, qy, qz, qw = quaternion_from_matrix(half_turn)
        self.assertAlmostEqual(qx * qx + qy * qy + qz * qz + qw * qw, 1.0, places=9)


# --------------------------------------------------------------------------
# Scene synthesis
# --------------------------------------------------------------------------


class SynthTests(unittest.TestCase):
    def test_rendered_frames_have_the_camera_size(self):
        _, frames = sequence(frames=3)
        self.assertEqual(frames[0].image.shape[:2], (RESOLUTION[1], RESOLUTION[0]))

    def test_rendered_frames_have_real_texture(self):
        """A flat grey render would still produce keypoints and fool a smoke test."""
        _, frames = sequence(frames=2)
        gray = cv2.cvtColor(frames[0].image, cv2.COLOR_BGR2GRAY)
        self.assertGreater(float(gray.std()), 12.0)

    def test_the_corridor_has_five_planes_and_a_wall_has_one(self):
        self.assertEqual(len(synth.corridor_world(camera()).planes), 5)
        self.assertEqual(len(synth.corridor_world(camera(), planar=True).planes), 1)

    def test_texture_is_sized_from_the_plane(self):
        """Square textures on a long wall smear, which ruins feature tracking."""
        tall = synth.textured_plane(
            np.array([[0, 0, 5], [20, 0, 5], [20, 3, 5], [0, 3, 5]], dtype=float), seed=0
        )
        self.assertGreater(tall.image.shape[1], tall.image.shape[0] * 3)

    def test_near_plane_clipping_keeps_points_in_front(self):
        points = np.array([[0, 0, 5.0], [0, 0, -5.0], [1, 0, 5.0]])
        clipped = synth._clip_near(points)
        self.assertTrue((clipped[:, 2] >= synth.NEAR_PLANE - 1e-9).all())

    def test_clipping_a_fully_visible_polygon_changes_nothing(self):
        points = np.array([[0, 0, 5.0], [1, 0, 5.0], [1, 1, 5.0]])
        self.assertEqual(len(synth._clip_near(points)), 3)

    def test_clipping_a_fully_hidden_polygon_leaves_nothing(self):
        points = np.array([[0, 0, -5.0], [1, 0, -5.0], [1, 1, -5.0]])
        self.assertEqual(len(synth._clip_near(points)), 0)

    def test_side_walls_survive_running_past_the_camera(self):
        """Without clipping these planes vanish, leaving the degenerate scene."""
        world = synth.corridor_world(camera())
        frame = world.render(look_at(np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, 6.0])))
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        # The background fill is a flat 110; a rendered corridor covers it.
        self.assertLess(float((gray == 110).mean()), 0.2)

    def test_every_path_produces_the_requested_poses(self):
        for name in synth.PATHS:
            poses = synth.PATHS[name](7)
            self.assertEqual(len(poses), 7, name)

    def test_rotation_path_does_not_move_the_camera(self):
        poses = synth.rotation_only_path(10)
        positions = np.array([pose[:3, 3] for pose in poses])
        self.assertLess(float(np.abs(positions).max()), 1e-9)

    def test_accelerating_path_speeds_up(self):
        poses = synth.accelerating_path(20)
        steps = np.linalg.norm(np.diff(np.array([p[:3, 3] for p in poses]), axis=0), axis=1)
        self.assertGreater(steps[-1], steps[0] * 5.0)

    def test_noise_changes_pixels_and_is_reproducible(self):
        _, plain = sequence(frames=2)
        _, noisy = sequence(frames=2, noise=15.0)
        _, again = sequence(frames=2, noise=15.0)
        self.assertFalse(np.array_equal(plain[0].image, noisy[0].image))
        self.assertTrue(np.array_equal(noisy[0].image, again[0].image))

    def test_invalid_path_name_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            synth.build_sequence(path="sideways", frames=3, camera=camera())

    def test_impossible_corridor_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            synth.corridor_world(camera(), width=0.0)


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


class FeatureTests(unittest.TestCase):
    def test_orb_is_a_binary_descriptor(self):
        self.assertTrue(is_binary(build_detector("orb")))

    def test_sift_is_not_a_binary_descriptor(self):
        self.assertFalse(is_binary(build_detector("sift")))

    def test_unknown_detector_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            build_detector("magic")

    def test_zero_feature_budget_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            build_detector("orb", features=0)

    def test_detection_finds_features_in_a_rendered_frame(self):
        _, frames = sequence(frames=1)
        found = detect(build_detector("orb"), frames[0].image)
        self.assertGreater(len(found), 300)
        self.assertTrue(found.usable)

    def test_detection_on_an_empty_image_is_safe(self):
        found = detect(build_detector("orb"), np.zeros((0, 0), dtype=np.uint8))
        self.assertEqual(len(found), 0)
        self.assertFalse(found.usable)

    def test_detection_on_a_blank_image_finds_nothing(self):
        found = detect(build_detector("orb"), np.zeros((120, 160, 3), dtype=np.uint8))
        self.assertEqual(len(found), 0)

    def test_matching_consecutive_frames_finds_correspondences(self):
        _, frames = sequence(frames=2)
        detector = build_detector("orb")
        matcher = Matcher(binary=is_binary(detector))
        matches = matcher.match(detect(detector, frames[0].image), detect(detector, frames[1].image))
        self.assertGreater(len(matches), 80)

    def test_cross_check_keeps_most_matches(self):
        """A cross-check that collapses the set is inverted, not strict."""
        _, frames = sequence(frames=2)
        detector = build_detector("orb")
        first = detect(detector, frames[0].image)
        second = detect(detector, frames[1].image)
        with_check = len(Matcher(cross_check=True).match(first, second))
        without = len(Matcher(cross_check=False).match(first, second))
        self.assertGreater(with_check, 0.5 * without)
        self.assertLessEqual(with_check, without)

    def test_a_stricter_ratio_keeps_fewer_matches(self):
        _, frames = sequence(frames=2)
        detector = build_detector("orb")
        first = detect(detector, frames[0].image)
        second = detect(detector, frames[1].image)
        strict = len(Matcher(ratio=0.6).match(first, second))
        loose = len(Matcher(ratio=0.95).match(first, second))
        self.assertLess(strict, loose)

    def test_matching_against_nothing_is_safe(self):
        _, frames = sequence(frames=1)
        detector = build_detector("orb")
        found = detect(detector, frames[0].image)
        empty = detect(detector, np.zeros((0, 0), dtype=np.uint8))
        self.assertEqual(len(Matcher().match(found, empty)), 0)

    def test_invalid_ratio_is_rejected(self):
        for bad in (0.0, -1.0, 1.5):
            with self.assertRaises(ConfigurationError):
                Matcher(ratio=bad)

    def test_displacement_matches_the_point_motion(self):
        _, frames = sequence(frames=2)
        detector = build_detector("orb")
        matches = Matcher().match(detect(detector, frames[0].image), detect(detector, frames[1].image))
        self.assertEqual(len(matches.displacement), len(matches))
        self.assertTrue((matches.displacement >= 0).all())


# --------------------------------------------------------------------------
# Relative pose
# --------------------------------------------------------------------------


def pose_between(frames, first: int, second: int):
    detector = build_detector("orb", features=2000)
    matcher = Matcher(binary=is_binary(detector))
    matches = matcher.match(
        detect(detector, frames[first].image), detect(detector, frames[second].image)
    )
    return matches, estimate_relative_pose(matches, camera())


class RelativePoseTests(unittest.TestCase):
    def test_rotation_is_recovered_almost_exactly(self):
        _, frames = sequence("straight", 4, step=0.3)
        _, relative = pose_between(frames, 0, 1)
        truth = invert_pose(frames[1].pose) @ frames[0].pose
        self.assertTrue(relative.ok)
        self.assertLess(rotation_angle(relative.rotation.T @ truth[:3, :3]), 0.5)

    def test_translation_direction_is_recovered(self):
        _, frames = sequence("straight", 4, step=0.3)
        _, relative = pose_between(frames, 0, 1)
        truth = invert_pose(frames[1].pose) @ frames[0].pose
        direction = truth[:3, 3] / np.linalg.norm(truth[:3, 3])
        self.assertGreater(float(np.dot(relative.translation, direction)), 0.99)

    def test_translation_comes_back_as_a_unit_vector(self):
        """Monocular geometry fixes the direction and never the length."""
        _, frames = sequence("straight", 4, step=0.3)
        _, relative = pose_between(frames, 0, 1)
        self.assertAlmostEqual(float(np.linalg.norm(relative.translation)), 1.0, places=6)

    def test_too_few_matches_fails_cleanly(self):
        from src.features import Matches

        empty = Matches(
            np.zeros((3, 2), dtype=np.float32),
            np.zeros((3, 2), dtype=np.float32),
            np.arange(3),
            np.arange(3),
        )
        relative = estimate_relative_pose(empty, camera())
        self.assertFalse(relative.ok)
        self.assertIn("matches", relative.reason)

    def test_pure_rotation_is_refused_rather_than_guessed(self):
        """No baseline means no translation to find; a confident answer is wrong."""
        _, frames = sequence("rotation", 6)
        _, relative = pose_between(frames, 0, 1)
        moved = relative.ok and float(np.linalg.norm(relative.translation)) > 1e-6
        self.assertFalse(moved)

    def test_inlier_ratio_is_high_on_a_clean_pair(self):
        _, frames = sequence("straight", 4, step=0.3)
        _, relative = pose_between(frames, 0, 1)
        self.assertGreater(relative.inlier_ratio, 0.5)

    def test_a_flat_wall_scores_as_planar(self):
        _, frames = sequence("curved", 4, planar=True)
        matches, _ = pose_between(frames, 0, 1)
        self.assertGreater(homography_support(matches), 0.95)

    def test_a_corridor_scores_lower_than_a_flat_wall(self):
        _, corridor = sequence("curved", 4)
        _, wall = sequence("curved", 4, planar=True)
        corridor_matches, _ = pose_between(corridor, 0, 1)
        wall_matches, _ = pose_between(wall, 0, 1)
        self.assertLess(homography_support(corridor_matches), homography_support(wall_matches))

    def test_parallax_is_near_zero_for_pure_rotation(self):
        """Take the rotation out and nothing is left -- there was no baseline.

        The true rotation is used rather than the solver's, because on this
        sequence the solver correctly refuses to return one at all. Feeding its
        identity fallback in here would measure raw optical flow, which is
        large when the camera spins, and would test the opposite of the point.
        """
        _, frames = sequence("rotation", 6)
        matches, _ = pose_between(frames, 0, 1)
        truth = invert_pose(frames[1].pose) @ frames[0].pose
        self.assertLess(median_parallax(matches, truth[:3, :3], camera()), 1.0)

    def test_parallax_is_substantial_when_the_camera_translates(self):
        _, frames = sequence("straight", 4, step=0.3)
        matches, _ = pose_between(frames, 0, 1)
        truth = invert_pose(frames[1].pose) @ frames[0].pose
        self.assertGreater(median_parallax(matches, truth[:3, :3], camera()), 2.0)


class TriangulationTests(unittest.TestCase):
    def test_points_land_in_front_of_both_cameras(self):
        _, frames = sequence("straight", 4, step=0.3)
        matches, relative = pose_between(frames, 0, 1)
        inliers = matches.subset(relative.inliers)
        points, valid = triangulate(inliers, camera(), relative.rotation, relative.translation)
        self.assertTrue(valid.any())
        self.assertTrue((points[valid][:, 2] > 0).all())

    def test_absurd_depths_are_rejected(self):
        _, frames = sequence("straight", 4, step=0.3)
        matches, relative = pose_between(frames, 0, 1)
        inliers = matches.subset(relative.inliers)
        points, valid = triangulate(
            inliers, camera(), relative.rotation, relative.translation, max_depth=1.0
        )
        self.assertTrue((np.linalg.norm(points[valid], axis=1) < 1.0).all())

    def test_triangulating_nothing_is_safe(self):
        from src.features import Matches

        empty = Matches(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=int),
        )
        points, valid = triangulate(empty, camera(), np.eye(3), np.array([1.0, 0, 0]))
        self.assertEqual(len(points), 0)
        self.assertEqual(len(valid), 0)

    def test_shared_features_finds_three_frame_tracks(self):
        _, frames = sequence("straight", 4, step=0.25)
        first, _ = pose_between(frames, 0, 1)
        second, _ = pose_between(frames, 1, 2)
        in_first, in_second = shared_features(first, second)
        self.assertEqual(len(in_first), len(in_second))
        self.assertGreater(len(in_first), 10)

    def test_shared_features_of_nothing_is_empty(self):
        from src.features import Matches

        empty = Matches(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=int),
        )
        a, b = shared_features(empty, empty)
        self.assertEqual(len(a), 0)
        self.assertEqual(len(b), 0)

    def test_relative_scale_needs_enough_shared_points(self):
        points = np.zeros((3, 3))
        valid = np.ones(3, dtype=bool)
        self.assertIsNone(
            relative_scale(points, valid, points, valid, np.arange(3), np.arange(3))
        )

    def test_relative_scale_of_identical_clouds_is_one(self):
        generator = np.random.default_rng(3)
        cloud = generator.normal(size=(40, 3)) + np.array([0.0, 0.0, 6.0])
        valid = np.ones(40, dtype=bool)
        index = np.arange(40)
        self.assertAlmostEqual(
            relative_scale(cloud, valid, cloud, valid, index, index), 1.0, places=6
        )

    def test_relative_scale_recovers_a_known_factor(self):
        generator = np.random.default_rng(5)
        cloud = generator.normal(size=(40, 3)) + np.array([0.0, 0.0, 6.0])
        valid = np.ones(40, dtype=bool)
        index = np.arange(40)
        # The later reconstruction is half the size, so the step doubled.
        self.assertAlmostEqual(
            relative_scale(cloud, valid, cloud * 0.5, valid, index, index), 2.0, places=6
        )

    def test_an_implausible_scale_is_refused(self):
        generator = np.random.default_rng(7)
        cloud = generator.normal(size=(40, 3)) + np.array([0.0, 0.0, 6.0])
        valid = np.ones(40, dtype=bool)
        index = np.arange(40)
        self.assertIsNone(
            relative_scale(cloud, valid, cloud * 1e-4, valid, index, index)
        )


# --------------------------------------------------------------------------
# Trajectory and evaluation
# --------------------------------------------------------------------------


class TrajectoryTests(unittest.TestCase):
    def test_a_new_trajectory_starts_at_the_origin(self):
        self.assertTrue(np.allclose(Trajectory().latest, np.eye(4)))

    def test_extending_moves_the_camera_the_other_way(self):
        """The solver's step maps points into the new frame; the camera moves opposite."""
        trajectory = Trajectory()
        trajectory.extend(np.eye(3), np.array([0.0, 0.0, -1.0]))
        self.assertAlmostEqual(float(trajectory.latest[2, 3]), 1.0, places=9)

    def test_path_length_adds_up(self):
        trajectory = Trajectory()
        for _ in range(4):
            trajectory.extend(np.eye(3), np.array([0.0, 0.0, -0.5]))
        self.assertAlmostEqual(trajectory.length, 2.0, places=9)

    def test_holding_repeats_the_pose_without_dropping_a_frame(self):
        trajectory = Trajectory()
        trajectory.extend(np.eye(3), np.array([0.0, 0.0, -1.0]))
        before = trajectory.latest.copy()
        trajectory.hold()
        self.assertEqual(len(trajectory), 3)
        self.assertTrue(np.allclose(trajectory.latest, before))

    def test_rotations_stay_orthonormal_over_many_steps(self):
        trajectory = Trajectory()
        angle = math.radians(5.0)
        turn = np.array(
            [[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
        )
        for _ in range(400):
            trajectory.extend(turn, np.array([0.0, 0.0, -0.1]))
        rotation = trajectory.latest[:3, :3]
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=9)

    def test_saving_writes_one_line_per_pose(self):
        trajectory = Trajectory()
        trajectory.extend(np.eye(3), np.array([0.0, 0.0, -1.0]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory.txt"
            trajectory.save(path)
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[0].split()), 8)


class AlignmentTests(unittest.TestCase):
    def test_identical_clouds_align_to_the_identity(self):
        generator = np.random.default_rng(1)
        points = generator.normal(size=(30, 3))
        alignment = umeyama(points, points)
        self.assertAlmostEqual(alignment.scale, 1.0, places=9)
        self.assertTrue(np.allclose(alignment.rotation, np.eye(3), atol=1e-8))

    def test_a_known_scale_is_recovered(self):
        generator = np.random.default_rng(2)
        points = generator.normal(size=(30, 3))
        self.assertAlmostEqual(umeyama(points, points * 3.0).scale, 3.0, places=6)

    def test_a_known_rotation_and_offset_are_recovered(self):
        generator = np.random.default_rng(4)
        points = generator.normal(size=(40, 3))
        angle = math.radians(35.0)
        turn = np.array(
            [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
        )
        moved = (turn @ points.T).T + np.array([2.0, -1.0, 0.5])
        alignment = umeyama(points, moved)
        self.assertTrue(np.allclose(alignment.apply(points), moved, atol=1e-8))

    def test_alignment_never_mirrors(self):
        """A reflection would make a mirrored trajectory score as perfect."""
        generator = np.random.default_rng(6)
        points = generator.normal(size=(40, 3))
        points[:, 1] *= 0.001  # nearly planar, where the SVD is tempted to reflect
        alignment = umeyama(points, points * np.array([1.0, 1.0, -1.0]))
        self.assertGreater(float(np.linalg.det(alignment.rotation)), 0.0)

    def test_mismatched_sets_are_rejected(self):
        with self.assertRaises(ValueError):
            umeyama(np.zeros((3, 3)), np.zeros((4, 3)))

    def test_align_positions_rescales_for_display(self):
        """The plot has to use the same alignment the metrics use."""
        truth = np.array([[0.0, 0, t] for t in np.linspace(0, 5, 20)])
        estimate = truth * 0.2
        aligned, _, alignment = align_positions(estimate, truth)
        self.assertAlmostEqual(alignment.scale, 5.0, places=5)
        self.assertTrue(np.allclose(aligned, truth, atol=1e-6))

    def test_align_positions_carries_the_map_with_it(self):
        truth = np.array([[0.0, 0, t] for t in np.linspace(0, 5, 20)])
        estimate = truth * 0.2
        points = np.array([[1.0, 0.0, 1.0]])
        _, moved, _ = align_positions(estimate, truth, points)
        self.assertIsNotNone(moved)
        self.assertTrue(np.allclose(moved, points * 5.0, atol=1e-6))


class EvaluationTests(unittest.TestCase):
    def test_a_perfect_estimate_scores_zero(self):
        poses = synth.curved_path(20)
        evaluation = evaluate(poses, poses)
        self.assertLess(evaluation.ate_rmse, 1e-6)
        self.assertLess(evaluation.rpe_rotation, 1e-6)

    def test_scale_alone_is_forgiven(self):
        """A monocular estimate cannot know scale, so it must not be charged for it."""
        poses = synth.curved_path(20)
        shrunk = []
        for pose in poses:
            scaled = pose.copy()
            scaled[:3, 3] *= 0.1
            shrunk.append(scaled)
        self.assertLess(evaluate(shrunk, poses).ate_rmse, 1e-6)

    def test_a_wrong_shape_is_not_forgiven(self):
        poses = synth.curved_path(20)
        bent = []
        for index, pose in enumerate(poses):
            moved = pose.copy()
            moved[0, 3] += 0.02 * index * index
            bent.append(moved)
        self.assertGreater(evaluate(bent, poses).ate_rmse, 0.05)

    def test_evaluation_needs_two_poses(self):
        with self.assertRaises(ValueError):
            evaluate([np.eye(4)], [np.eye(4)])

    def test_drift_percent_is_error_over_distance(self):
        poses = synth.straight_path(20, step=0.5)
        evaluation = evaluate(poses, poses)
        self.assertAlmostEqual(evaluation.drift_percent, 0.0, places=6)
        self.assertAlmostEqual(evaluation.truth_length, 9.5, places=6)


# --------------------------------------------------------------------------
# The pipeline end to end
# --------------------------------------------------------------------------


class PipelineTests(unittest.TestCase):
    def test_a_straight_run_tracks_every_frame(self):
        _, frames = sequence("straight", 20, step=0.25)
        odometry = run_sequence([frame.image for frame in frames], camera())
        self.assertEqual(odometry.summary()["lost"], 0)

    def test_a_straight_run_is_accurate(self):
        _, frames = sequence("straight", 25, step=0.25)
        odometry = run_sequence([frame.image for frame in frames], camera())
        evaluation = evaluate(odometry.trajectory.poses, [frame.pose for frame in frames])
        self.assertLess(evaluation.drift_percent, 5.0)
        self.assertLess(evaluation.rpe_rotation, 0.2)

    def test_a_curved_run_is_accurate(self):
        _, frames = sequence("curved", 25)
        odometry = run_sequence([frame.image for frame in frames], camera())
        evaluation = evaluate(odometry.trajectory.poses, [frame.pose for frame in frames])
        self.assertLess(evaluation.drift_percent, 6.0)

    def test_one_pose_is_produced_per_frame_even_when_tracking_fails(self):
        """Dropping a frame would break any comparison with ground truth."""
        _, frames = sequence("rotation", 15)
        odometry = run_sequence([frame.image for frame in frames], camera())
        self.assertEqual(len(odometry.trajectory), len(frames))
        self.assertEqual(len(odometry.results), len(frames))

    def test_a_planar_scene_is_markedly_worse(self):
        _, corridor = sequence("curved", 20)
        _, wall = sequence("curved", 20, planar=True)
        good = evaluate(
            run_sequence([f.image for f in corridor], camera()).trajectory.poses,
            [f.pose for f in corridor],
        )
        bad = evaluate(
            run_sequence([f.image for f in wall], camera()).trajectory.poses,
            [f.pose for f in wall],
        )
        self.assertGreater(bad.rpe_rotation, good.rpe_rotation * 3.0)

    def test_the_map_accumulates_points(self):
        _, frames = sequence("straight", 12, step=0.25)
        odometry = run_sequence([frame.image for frame in frames], camera())
        self.assertGreater(len(odometry.map), 200)

    def test_mapping_can_be_turned_off(self):
        _, frames = sequence("straight", 8, step=0.25)
        odometry = run_sequence(
            [frame.image for frame in frames], camera(), OdometryConfig(map_points=False)
        )
        self.assertEqual(len(odometry.map), 0)

    def test_the_map_respects_its_limit(self):
        sparse = SparseMap(limit=10)
        self.assertEqual(sparse.add(np.zeros((50, 3))), 10)
        self.assertEqual(sparse.add(np.zeros((50, 3))), 0)
        self.assertEqual(len(sparse), 10)

    def test_the_first_frame_produces_no_motion(self):
        _, frames = sequence("straight", 3, step=0.25)
        odometry = VisualOdometry(camera())
        first = odometry.process(frames[0].image)
        self.assertIsNone(first.relative)
        self.assertEqual(len(odometry.trajectory), 1)

    def test_an_empty_sequence_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            run_sequence([], camera())

    def test_blank_frames_lose_tracking_without_crashing(self):
        blank = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(5)]
        odometry = run_sequence(blank, Camera.from_fov(160, 120, 60.0))
        self.assertEqual(odometry.summary()["tracked"], 1)  # only the first frame


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


class RenderTests(unittest.TestCase):
    def test_viewport_centres_the_data(self):
        points = np.array([[0.0, 0, 0], [2.0, 0, 2.0]])
        view = Viewport.fit([points], 200, 200)
        projected = view.project(points)
        self.assertAlmostEqual(float(projected[:, 0].mean()), 100.0, places=4)

    def test_viewport_puts_further_away_higher_up(self):
        """z grows away from the camera; image y grows downward."""
        view = Viewport.fit([np.array([[0.0, 0, 0], [0.0, 0, 10.0]])], 200, 200)
        near = view.project(np.array([[0.0, 0.0, 0.0]]))[0]
        far = view.project(np.array([[0.0, 0.0, 10.0]]))[0]
        self.assertLess(far[1], near[1])

    def test_viewport_survives_an_empty_cloud(self):
        self.assertIsInstance(Viewport.fit([], 100, 100), Viewport)

    def test_map_plot_has_the_requested_size(self):
        plot = draw_map(np.array([[0.0, 0, 0], [1.0, 0, 1.0]]), width=320, height=240)
        self.assertEqual(plot.shape, (240, 320, 3))

    def test_map_plot_draws_something(self):
        plot = draw_map(np.array([[0.0, 0, t] for t in np.linspace(0, 5, 20)]), width=200, height=200)
        self.assertGreater(int(plot.sum()), 0)

    def test_outliers_do_not_squash_the_plot(self):
        """One badly triangulated point at 500 m must not shrink the path to a dot."""
        points = np.vstack([np.random.default_rng(0).normal(size=(200, 3)), [[0, 0, 500.0]]])
        trimmed = __import__("src.render", fromlist=["_trimmed"])._trimmed(points)
        self.assertLess(float(np.linalg.norm(trimmed, axis=1).max()), 100.0)

    def test_frame_overlay_leaves_the_input_alone(self):
        _, frames = sequence("straight", 2, step=0.25)
        odometry = VisualOdometry(camera())
        odometry.process(frames[0].image)
        result = odometry.process(frames[1].image)
        before = frames[1].image.copy()
        draw_frame_overlay(frames[1].image, result, fps=24.0)
        self.assertTrue(np.array_equal(frames[1].image, before))

    def test_side_by_side_pads_to_the_taller_image(self):
        joined = side_by_side(
            np.zeros((100, 60, 3), dtype=np.uint8), np.zeros((140, 40, 3), dtype=np.uint8)
        )
        self.assertEqual(joined.shape, (140, 100, 3))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


class ArgumentTests(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(parse_size("640x480"), (640, 480))

    def test_parse_size_rejects_nonsense(self):
        for bad in ["640", "axb", "0x480"]:
            with self.assertRaises(Exception):
                parse_size(bad)

    def test_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.detector, "orb")
        self.assertEqual(args.features, 2000)
        self.assertFalse(args.relative_scale)

    def test_two_sources_are_rejected(self):
        args = build_parser().parse_args(["--video", "a.mp4", "--synthetic", "curved"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_missing_video_is_reported(self):
        args = build_parser().parse_args(["--video", "nope.mp4"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_images_path_must_be_a_directory(self):
        args = build_parser().parse_args(["--images", "nope"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_calibration_file_must_exist(self):
        args = build_parser().parse_args(["--calibration", "nope.json"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_calibration_is_rescaled_to_the_frame_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            camera().save(path)
            args = build_parser().parse_args(["--calibration", str(path)])
            config = resolve_config(args)
            resolved = resolve_camera(config, 320, 240)
            self.assertAlmostEqual(resolved.fx, camera().fx / 2.0, places=4)

    def test_field_of_view_is_used_without_a_calibration(self):
        config = resolve_config(build_parser().parse_args(["--fov", "80"]))
        self.assertAlmostEqual(resolve_camera(config, 640, 480).horizontal_fov, 80.0, places=4)


class FpsMeterTests(unittest.TestCase):
    def test_no_reading_before_two_frames(self):
        self.assertEqual(FpsMeter().value, 0.0)

    def test_rate_from_a_fake_clock(self):
        times = iter([0.0, 0.05, 0.10, 0.15, 0.20])
        meter = FpsMeter(window=10, clock=lambda: next(times))
        for _ in range(5):
            meter.tick()
        self.assertAlmostEqual(meter.value, 20.0, places=4)


class EndToEndTests(unittest.TestCase):
    def test_synthetic_run_writes_results(self):
        with tempfile.TemporaryDirectory() as folder:
            with quiet() as output:
                code = main(
                    [
                        "--synthetic", "straight",
                        "--frames", "15",
                        "--no-display",
                        "--results", folder,
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("accuracy against ground truth", output.getvalue())
            for name in ("trajectory.txt", "trajectory.png", "summary.json", "evaluation.json"):
                self.assertTrue((Path(folder) / name).exists(), name)
            evaluation = json.loads((Path(folder) / "evaluation.json").read_text(encoding="utf-8"))
            self.assertLess(evaluation["drift_percent"], 10.0)

    def test_planar_run_still_completes(self):
        with tempfile.TemporaryDirectory() as folder:
            with quiet():
                code = main(
                    ["--synthetic", "curved", "--planar", "--frames", "10",
                     "--no-display", "--results", folder, "--quiet"]
                )
            self.assertEqual(code, 0)

    def test_image_directory_round_trip(self):
        """Render to disk, then replay through --images."""
        _, frames = sequence("straight", 10, step=0.25)
        with tempfile.TemporaryDirectory() as folder:
            for frame in frames:
                cv2.imwrite(str(Path(folder) / f"frame-{frame.index:05d}.png"), frame.image)
            with quiet() as output:
                code = main(
                    ["--images", folder, "--no-display", "--no-results", "--quiet", "--fov", "60"]
                )
            self.assertEqual(code, 0)
            self.assertIn("No ground truth", output.getvalue())

    def test_missing_source_exits_with_an_error(self):
        with quiet() as output:
            self.assertEqual(main(["--video", "nope.mp4", "--no-display"]), 2)
        self.assertIn("not found", output.getvalue())

    def test_max_frames_stops_early(self):
        with tempfile.TemporaryDirectory() as folder:
            with quiet() as output:
                main(
                    ["--synthetic", "straight", "--frames", "40", "--max-frames", "8",
                     "--no-display", "--results", folder, "--quiet"]
                )
            summary = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
            self.assertLessEqual(summary["frames"], 9)


if __name__ == "__main__":
    unittest.main()
