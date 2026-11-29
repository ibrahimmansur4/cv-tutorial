"""Tests for the object-tracker benchmark.

Every sequence is rendered by the project, so each test knows the true box in
every frame and which frames the target is hidden in.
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
from src.app import build_parser, load_sequence, main, resolve_config
from src.chart import (
    SERIES,
    bar_chart,
    bgr,
    grid,
    line_chart,
    overlap_over_time,
    series_colour,
)
from src.errors import ConfigurationError, MediaError, TrackerError
from src.evaluate import (
    FAILURE_OVERLAP,
    centre_error,
    iou,
    precision_curve,
    run_all,
    run_tracker,
    success_curve,
    summarise,
)
from src.render import annotate_frame, contact_sheet, draw_box, status_strip, write_comparison_video
from src.trackers import (
    ALL_NAMES,
    DEFAULT_SET,
    SPECS,
    available,
    create,
    describe,
    init,
    resolve,
    update,
)


@contextlib.contextmanager
def quiet():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        yield buffer


def sequence(kind: str = "smooth", frames: int = 40, **kwargs):
    return synth.build_sequence(kind, frames=frames, **kwargs)


FAST_TRACKERS = ("MOSSE", "MedianFlow")  # quick enough to use in many tests


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


class OverlapTests(unittest.TestCase):
    def test_identical_boxes_overlap_completely(self):
        self.assertAlmostEqual(iou((10, 10, 50, 50), (10, 10, 50, 50)), 1.0, places=9)

    def test_disjoint_boxes_do_not_overlap(self):
        self.assertEqual(iou((0, 0, 10, 10), (100, 100, 10, 10)), 0.0)

    def test_a_known_half_overlap(self):
        """Two unit squares offset by half: intersection 0.5, union 1.5."""
        self.assertAlmostEqual(iou((0, 0, 1, 1), (0.5, 0, 1, 1)), 0.5 / 1.5, places=9)

    def test_a_missing_box_overlaps_nothing(self):
        self.assertEqual(iou(None, (0, 0, 10, 10)), 0.0)
        self.assertEqual(iou((0, 0, 10, 10), None), 0.0)

    def test_a_degenerate_box_overlaps_nothing(self):
        self.assertEqual(iou((0, 0, 0, 10), (0, 0, 10, 10)), 0.0)

    def test_touching_boxes_do_not_overlap(self):
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 10, 10)), 0.0)

    def test_a_contained_box_overlaps_by_area_ratio(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 5, 5)), 25.0 / 100.0, places=9)

    def test_centre_error_of_identical_boxes_is_zero(self):
        self.assertAlmostEqual(centre_error((0, 0, 10, 10), (0, 0, 10, 10)), 0.0)

    def test_centre_error_measures_pixels(self):
        self.assertAlmostEqual(centre_error((0, 0, 10, 10), (3, 4, 10, 10)), 5.0, places=9)

    def test_centre_error_ignores_size(self):
        """Precision is blind to the box size, which is why success exists too."""
        self.assertAlmostEqual(centre_error((0, 0, 10, 10), (-5, -5, 20, 20)), 0.0, places=9)

    def test_a_missing_box_has_infinite_centre_error(self):
        self.assertEqual(centre_error(None, (0, 0, 10, 10)), float("inf"))


# --------------------------------------------------------------------------
# The sequences
# --------------------------------------------------------------------------


class SequenceTests(unittest.TestCase):
    def test_every_sequence_renders(self):
        for kind in synth.SEQUENCES:
            rendered = sequence(kind, frames=12)
            self.assertEqual(len(rendered), 12, kind)
            self.assertEqual(len(rendered.boxes), 12, kind)

    def test_frames_are_the_requested_size(self):
        self.assertEqual(sequence(frames=5).frames[0].shape[:2], (480, 640))

    def test_boxes_stay_inside_the_frame(self):
        rendered = sequence("smooth", frames=60)
        width, height = rendered.size
        for x, y, box_width, box_height in rendered.boxes:
            self.assertGreaterEqual(x, -1)
            self.assertGreaterEqual(y, -1)
            self.assertLessEqual(x + box_width, width + 1)
            self.assertLessEqual(y + box_height, height + 1)

    def test_difficulty_does_not_depend_on_sequence_length(self):
        """Motion is pixels per frame, so --frames must not change the task.

        Specified as a fraction of the sequence instead, a 30-frame run moves
        the target twice as far per frame as a 60-frame one and quietly fails
        trackers that the longer run passes.
        """
        steps = {}
        for count in (30, 60, 120):
            boxes = sequence("smooth", frames=count).boxes
            moves = [
                np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(boxes, boxes[1:])
            ]
            steps[count] = float(np.median(moves))
        values = list(steps.values())
        self.assertAlmostEqual(values[0], values[1], delta=0.6)
        self.assertAlmostEqual(values[1], values[2], delta=0.6)

    def test_the_fast_sequence_moves_further_than_the_smooth_one(self):
        def median_step(kind: str, **kwargs) -> float:
            boxes = sequence(kind, frames=40, **kwargs).boxes
            return float(
                np.median([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(boxes, boxes[1:])])
            )

        self.assertGreater(median_step("fast"), median_step("smooth") * 3)

    def test_the_scale_sequence_changes_size(self):
        sizes = [box[2] for box in sequence("scale", frames=120).boxes]
        self.assertGreater(max(sizes), min(sizes) * 1.8)

    def test_the_occlusion_sequence_hides_the_target(self):
        rendered = sequence("occlusion", frames=120)
        hidden = ~np.array(rendered.visible, dtype=bool)
        self.assertTrue(hidden.any())
        self.assertLess(float(hidden.mean()), 0.5)

    def test_hidden_frames_are_contiguous(self):
        """The target goes behind one bar once, so there is one hidden run."""
        rendered = sequence("occlusion", frames=120)
        hidden = np.flatnonzero(~np.array(rendered.visible, dtype=bool))
        self.assertTrue(np.all(np.diff(hidden) == 1))

    def test_the_illumination_sequence_changes_brightness(self):
        means = [float(frame.mean()) for frame in sequence("illumination", frames=90).frames]
        self.assertGreater(max(means), min(means) * 1.6)

    def test_the_deformation_sequence_changes_aspect_ratio(self):
        ratios = [box[2] / box[3] for box in sequence("deformation", frames=90).boxes]
        self.assertGreater(max(ratios), min(ratios) * 1.8)

    def test_the_clutter_sequence_renders_distractors(self):
        plain = sequence("smooth", frames=10, size=56)
        cluttered = sequence("clutter", frames=10)
        self.assertFalse(np.array_equal(plain.frames[5], cluttered.frames[5]))

    def test_an_unknown_sequence_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            sequence("teleport")

    def test_a_one_frame_sequence_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            sequence(frames=1)

    def test_a_tiny_frame_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            synth.build_sequence("smooth", frames=10, width=32, height=32)

    def test_noise_is_reproducible(self):
        first = sequence(frames=6, noise=12.0)
        second = sequence(frames=6, noise=12.0)
        self.assertTrue(np.array_equal(first.frames[3], second.frames[3]))


# --------------------------------------------------------------------------
# The tracker wrappers
# --------------------------------------------------------------------------


class TrackerRegistryTests(unittest.TestCase):
    def test_the_roadmap_four_are_present(self):
        for name in ("KCF", "CSRT", "MOSSE", "MedianFlow"):
            self.assertIn(name, SPECS)

    def test_available_returns_a_subset_of_the_registry(self):
        self.assertTrue(set(available()) <= set(ALL_NAMES))

    def test_the_default_set_is_available(self):
        self.assertTrue(set(DEFAULT_SET) <= set(available()))

    def test_resolve_is_case_insensitive(self):
        self.assertEqual(resolve(["csrt", "KcF"]), ["CSRT", "KCF"])

    def test_resolve_removes_duplicates(self):
        self.assertEqual(resolve(["KCF", "KCF"]), ["KCF"])

    def test_resolve_of_nothing_gives_the_default_set(self):
        self.assertEqual(resolve(None), list(DEFAULT_SET))

    def test_resolve_all_gives_everything(self):
        self.assertEqual(resolve(["all"]), list(ALL_NAMES))

    def test_an_unknown_tracker_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            resolve(["magic"])

    def test_every_available_tracker_can_be_created(self):
        for name in available():
            self.assertIsNotNone(create(name))

    def test_describe_reports_the_scale_behaviour(self):
        self.assertTrue(describe("CSRT").adapts_scale)
        self.assertFalse(describe("MOSSE").adapts_scale)

    def test_a_fresh_tracker_is_made_each_time(self):
        """Reusing one carries its learned appearance into the next sequence."""
        self.assertIsNot(create("MOSSE"), create("MOSSE"))


class TrackerCallTests(unittest.TestCase):
    def test_init_and_update_follow_a_static_target(self):
        rendered = sequence("smooth", frames=6)
        tracker = create("MOSSE")
        self.assertTrue(init(tracker, rendered.frames[0], rendered.first_box))
        ok, box = update(tracker, rendered.frames[1])
        self.assertTrue(ok)
        self.assertIsNotNone(box)

    def test_a_zero_area_box_is_rejected(self):
        rendered = sequence(frames=3)
        with self.assertRaises(ConfigurationError):
            init(create("MOSSE"), rendered.frames[0], (10, 10, 0, 10))

    def test_update_on_a_broken_frame_reports_loss_rather_than_raising(self):
        """A benchmark that stops at the first exception measures nothing."""
        rendered = sequence(frames=3)
        tracker = create("MOSSE")
        init(tracker, rendered.frames[0], rendered.first_box)
        ok, box = update(tracker, np.zeros((4, 4, 3), dtype=np.uint8))
        self.assertFalse(ok)
        self.assertIsNone(box)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


class EvaluationTests(unittest.TestCase):
    def test_a_tracker_follows_the_smooth_sequence(self):
        result = run_tracker("MOSSE", sequence("smooth", frames=50))
        self.assertGreater(result.success_auc, 0.5)
        self.assertGreater(result.precision_rate(), 0.8)

    def test_the_first_frame_is_not_scored(self):
        """It is where the tracker was told the answer; counting it inflates everything."""
        result = run_tracker("MOSSE", sequence(frames=20))
        self.assertFalse(bool(result.scored[0]))

    def test_occluded_frames_are_excluded_from_scoring(self):
        rendered = sequence("occlusion", frames=100)
        result = run_tracker("MOSSE", rendered)
        hidden = ~np.array(rendered.visible, dtype=bool)
        self.assertFalse(bool((result.scored & hidden).any()))

    def test_success_auc_is_between_zero_and_one(self):
        for name in FAST_TRACKERS:
            result = run_tracker(name, sequence(frames=30))
            self.assertGreaterEqual(result.success_auc, 0.0)
            self.assertLessEqual(result.success_auc, 1.0)

    def test_success_rate_falls_as_the_threshold_rises(self):
        result = run_tracker("MOSSE", sequence(frames=40))
        self.assertGreaterEqual(result.success_rate(0.1), result.success_rate(0.9))

    def test_a_reported_failure_still_scores_zero(self):
        """Declining to answer is not the same as being right."""
        result = run_tracker("MedianFlow", sequence("fast", frames=60, jump=70.0))
        lost = ~np.array(result.reported_ok, dtype=bool)
        if lost.any():
            self.assertTrue(np.all(result.overlaps[lost] == 0.0))

    def test_frames_and_timing_are_recorded(self):
        result = run_tracker("MOSSE", sequence(frames=30))
        self.assertEqual(result.frames, 29)
        self.assertGreater(result.fps, 0.0)

    def test_a_curve_has_the_requested_number_of_points(self):
        result = run_tracker("MOSSE", sequence(frames=20))
        thresholds, rates = success_curve(result, points=21)
        self.assertEqual(len(thresholds), 21)
        self.assertEqual(len(rates), 21)

    def test_precision_curve_spans_the_requested_range(self):
        result = run_tracker("MOSSE", sequence(frames=20))
        thresholds, _ = precision_curve(result, limit=40.0, points=11)
        self.assertAlmostEqual(float(thresholds[-1]), 40.0)

    def test_running_all_returns_one_result_each(self):
        results = run_all(list(FAST_TRACKERS), sequence(frames=25))
        self.assertEqual([r.tracker for r in results], list(FAST_TRACKERS))

    def test_a_single_frame_sequence_is_rejected(self):
        from src.evaluate import EvaluationError

        single = synth.Sequence((np.zeros((40, 40, 3), np.uint8),), ((0, 0, 10, 10),), (True,))
        with self.assertRaises(EvaluationError):
            run_tracker("MOSSE", single)

    def test_recovery_is_none_when_the_track_never_dropped(self):
        """"Did not need to recover" must not be reported as "failed to"."""
        result = run_tracker("MOSSE", sequence("smooth", frames=40))
        if (result.overlaps[result.scored] > FAILURE_OVERLAP).all():
            self.assertIsNone(result.recovered)

    def test_failure_frame_requires_a_permanent_loss(self):
        """A dip that recovers is not a failure."""
        result = run_tracker("MOSSE", sequence("smooth", frames=40))
        if result.failure_frame is not None:
            after = result.overlaps[result.failure_frame :]
            self.assertTrue(np.all(after <= FAILURE_OVERLAP))

    def test_summarise_ranks_by_auc(self):
        rendered = sequence(frames=30)
        results = run_all(list(FAST_TRACKERS), rendered)
        summaries = summarise(results)
        self.assertEqual(len(summaries), len(FAST_TRACKERS))
        self.assertGreaterEqual(summaries[0].success_auc, summaries[-1].success_auc)

    def test_summarise_keeps_the_per_sequence_scores(self):
        results = [
            run_tracker("MOSSE", sequence("smooth", frames=25)),
            run_tracker("MOSSE", sequence("fast", frames=25)),
        ]
        summary = summarise(results)[0]
        self.assertEqual(summary.sequences, 2)
        self.assertIn("smooth", summary.per_sequence)


class BehaviourTests(unittest.TestCase):
    """The findings the README rests on, pinned as tests."""

    def test_a_scale_adaptive_tracker_beats_a_fixed_one_on_growth(self):
        rendered = sequence("scale", frames=100)
        adaptive = run_tracker("CSRT", rendered).success_auc
        fixed = run_tracker("MOSSE", rendered).success_auc
        self.assertGreater(adaptive, fixed)

    def test_fixed_scale_keeps_its_centre_while_losing_overlap(self):
        """Precision stays high, success collapses -- the gap is the scale story."""
        result = run_tracker("MOSSE", sequence("scale", frames=100))
        self.assertGreater(result.precision_rate(), result.success_rate() + 0.2)

    def test_only_a_redetecting_tracker_recovers_from_occlusion(self):
        rendered = sequence("occlusion", frames=120)
        redetecting = run_tracker("TLD", rendered)
        plain = run_tracker("CSRT", rendered)
        self.assertGreater(redetecting.success_rate(), plain.success_rate())

    def test_mosse_is_much_faster_than_csrt(self):
        rendered = sequence(frames=40)
        self.assertGreater(
            run_tracker("MOSSE", rendered).fps, run_tracker("CSRT", rendered).fps * 5
        )

    def test_fast_motion_defeats_a_correlation_filter(self):
        rendered = sequence("fast", frames=60, jump=60.0)
        self.assertLess(run_tracker("MOSSE", rendered).success_auc, 0.5)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------


class ChartTests(unittest.TestCase):
    def test_hex_becomes_bgr(self):
        self.assertEqual(bgr("#2a78d6"), (0xD6, 0x78, 0x2A))

    def test_a_bad_hex_colour_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            bgr("#fff")

    def test_series_colours_are_stable_and_in_order(self):
        """Filtering the set must not repaint the survivors."""
        self.assertEqual(series_colour(0), bgr(SERIES[0]))
        self.assertEqual(series_colour(2), bgr(SERIES[2]))

    def test_a_ninth_series_is_refused_rather_than_generated(self):
        with self.assertRaises(ConfigurationError):
            series_colour(len(SERIES))

    def test_a_line_chart_is_drawn(self):
        xs = np.linspace(0, 1, 20)
        chart = line_chart(
            [("a", xs, xs), ("b", xs, 1 - xs)],
            title="t", x_label="x", y_label="y", width=400, height=320,
        )
        self.assertEqual(chart.shape, (320, 400, 3))

    def test_a_chart_needs_a_series(self):
        with self.assertRaises(ConfigurationError):
            line_chart([], title="t", x_label="x", y_label="y")

    def test_a_bar_chart_is_drawn(self):
        chart = bar_chart([("a", 1.0), ("b", 0.5)], title="t", width=400, height=300)
        self.assertEqual(chart.shape, (300, 400, 3))

    def test_a_bar_chart_needs_bars(self):
        with self.assertRaises(ConfigurationError):
            bar_chart([], title="t")

    def test_a_log_scale_bar_chart_handles_a_wide_range(self):
        chart = bar_chart(
            [("fast", 2000.0), ("slow", 8.0)], title="t", log_scale=True, width=400, height=300
        )
        self.assertEqual(chart.shape, (300, 400, 3))

    def test_overlap_over_time_shades_hidden_frames(self):
        values = np.linspace(1.0, 0.0, 40)
        hidden = np.zeros(40, dtype=bool)
        hidden[10:20] = True
        plain = overlap_over_time([("a", values)], title="t", width=400, height=300)
        shaded = overlap_over_time(
            [("a", values)], title="t", width=400, height=300, hidden=hidden
        )
        self.assertFalse(np.array_equal(plain, shaded))

    def test_grid_tiles_charts(self):
        panels = [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(3)]
        self.assertEqual(grid(panels, columns=2).shape, (200, 240, 3))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


class RenderTests(unittest.TestCase):
    def test_drawing_a_box_changes_the_frame(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        draw_box(frame, (10, 10, 40, 40), (0, 255, 0), label="x")
        self.assertGreater(int(frame.sum()), 0)

    def test_drawing_a_missing_box_is_safe(self):
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        draw_box(frame, None, (0, 255, 0))
        self.assertEqual(int(frame.sum()), 0)

    def test_a_label_at_the_top_edge_stays_inside(self):
        frame = np.zeros((60, 200, 3), dtype=np.uint8)
        draw_box(frame, (5, 0, 40, 20), (0, 255, 0), label="top")
        self.assertGreater(int(frame.sum()), 0)

    def test_annotating_leaves_the_original_frame_alone(self):
        rendered = sequence(frames=12)
        results = run_all(["MOSSE"], rendered)
        before = rendered.frames[5].copy()
        annotate_frame(rendered.frames[5], 5, results, rendered.boxes[5])
        self.assertTrue(np.array_equal(rendered.frames[5], before))

    def test_the_status_strip_has_the_requested_size(self):
        rendered = sequence(frames=12)
        results = run_all(["MOSSE"], rendered)
        self.assertEqual(status_strip(results, 5, 400, height=30).shape, (30, 400, 3))

    def test_a_contact_sheet_tiles_frames(self):
        rendered = sequence(frames=24)
        results = run_all(["MOSSE"], rendered)
        sheet = contact_sheet(rendered, results, count=6, columns=3, scale=0.5)
        self.assertEqual(sheet.shape[0], 2 * int(480 * 0.5))

    def test_a_comparison_video_is_written(self):
        rendered = sequence(frames=16)
        results = run_all(["MOSSE"], rendered)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.avi"
            count = write_comparison_video(path, rendered, results)
            self.assertEqual(count, 16)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


class ArgumentTests(unittest.TestCase):
    def test_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.synthetic, "smooth")
        self.assertEqual(args.frames, 120)

    def test_a_video_needs_an_initial_box(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            path.write_bytes(b"placeholder")
            args = build_parser().parse_args(["--video", str(path)])
            with self.assertRaises(ConfigurationError) as caught:
                resolve_config(args)
            self.assertIn("--roi", str(caught.exception))

    def test_a_missing_video_is_reported(self):
        args = build_parser().parse_args(["--video", "nope.avi", "--roi", "1,2,3,4"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_an_unknown_tracker_is_rejected(self):
        args = build_parser().parse_args(["--tracker", "magic"])
        with self.assertRaises(ConfigurationError):
            resolve_config(args)

    def test_a_malformed_roi_is_rejected(self):
        # argparse turns a type error into SystemExit, which is a BaseException
        # and so is not caught by assertRaises(Exception).
        for bad in ["1,2,3", "a,b,c,d", "1,2,0,4"]:
            with quiet(), self.assertRaises(SystemExit):
                build_parser().parse_args(["--roi", bad])

    def test_a_video_has_no_ground_truth(self):
        """Accuracy numbers against a repeated initial box would be meaningless."""
        rendered = sequence(frames=10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, rendered.size
            )
            for frame in rendered.frames:
                writer.write(frame)
            writer.release()
            config = resolve_config(
                build_parser().parse_args(
                    ["--video", str(path), "--roi", "100,200,64,64", "--tracker", "MOSSE"]
                )
            )
            _, has_truth = load_sequence(config)
        self.assertFalse(has_truth)


class EndToEndTests(unittest.TestCase):
    def test_a_synthetic_run_writes_charts_and_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "report.json"
            with quiet() as output:
                code = main(
                    ["--sequence", "smooth", "--frames", "40",
                     "--tracker", "MOSSE", "--tracker", "MedianFlow",
                     "--out", folder, "--results", str(report), "--quiet"]
                )
            self.assertEqual(code, 0)
            for name in ("success.png", "precision.png", "accuracy.png",
                         "speed.png", "overlap.png", "summary.png", "frames.png"):
                self.assertTrue((Path(folder) / name).exists(), name)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(data["has_ground_truth"])
            self.assertEqual(len(data["trackers"]), 2)

    def test_the_table_is_printed(self):
        with quiet() as output:
            main(["--sequence", "smooth", "--frames", "30", "--tracker", "MOSSE",
                  "--no-charts"])
        text = output.getvalue()
        self.assertIn("AUC", text)
        self.assertIn("MOSSE", text)

    def test_listing_trackers_works(self):
        with quiet() as output:
            self.assertEqual(main(["--list"]), 0)
        self.assertIn("CSRT", output.getvalue())

    def test_a_comparison_video_is_written_from_the_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.avi"
            with quiet():
                main(["--sequence", "smooth", "--frames", "20", "--tracker", "MOSSE",
                      "--no-charts", "--save-video", str(path), "--quiet"])
            self.assertTrue(path.exists())

    def test_a_non_video_output_name_is_rejected(self):
        with quiet() as output:
            code = main(["--sequence", "smooth", "--frames", "10", "--tracker", "MOSSE",
                         "--no-charts", "--save-video", "out.txt"])
        self.assertEqual(code, 2)
        self.assertIn("not a video filename", output.getvalue())

    def test_a_missing_video_exits_with_an_error(self):
        with quiet() as output:
            self.assertEqual(main(["--video", "nope.avi", "--roi", "1,2,3,4"]), 2)
        self.assertIn("not found", output.getvalue())


if __name__ == "__main__":
    unittest.main()
