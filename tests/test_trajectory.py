"""Check the trajectory CLI with synthetic frames and no video codec."""

import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "clip_ball.csv"
        self.output = Path(tmp.name) / "clip_traj.mp4"
        with_capture = patch("cv2.VideoCapture")
        self.cap = with_capture.start().return_value
        self.addCleanup(with_capture.stop)
        self.cap.get.side_effect = {
            cv2.CAP_PROP_FRAME_WIDTH: 32, cv2.CAP_PROP_FRAME_HEIGHT: 24, cv2.CAP_PROP_FPS: 29.97,
        }.get
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        self.cap.read.side_effect = [(True, frame), (True, frame), (False, None)]
        with_writer = patch("cv2.VideoWriter")
        self.writer = with_writer.start()
        self.addCleanup(with_writer.stop)
        self.writer.side_effect = self.open_writer

    def open_writer(self, path, *args):
        Path(path).write_bytes(b"new video")
        return self.writer.return_value

    def render(self, rows):
        self.csv.write_text("Frame,Visibility,X,Y\n" + rows, encoding="utf-8")
        script = str(Path(__file__).resolve().parents[1] / "show_trajectory.py")
        args = [script, "--video_file", "clip.mp4", "--csv_file", str(self.csv),
                "--traj_len", "1", "--save_dir", str(self.csv.parent)]
        with patch.object(sys, "argv", args):
            runpy.run_path(script, run_name="__main__")

    def test_frame_number_controls_marker_and_video_keeps_fps(self):
        self.render("1,0,ignored,\n0,1,10,12\n")
        first, second = self.writer.return_value.write.call_args_list
        self.assertTrue(first.args[0].any())
        self.assertFalse(second.args[0].any())
        self.assertEqual(self.writer.call_args.args[2], 29.97)
        self.assertEqual(self.output.read_bytes(), b"new video")

    def test_visibility_is_binary_and_visible_positions_must_be_finite(self):
        for row in ("0,2,0,0", "0,,0,0", "0,1,,4", "0,1,0,inf", "0,1,typo,7"):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "Visibility|coordinates"):
                self.render(row + "\n1,0,0,0\n")
        self.writer.assert_not_called()

    def test_incomplete_csv_reports_mismatch_and_closes_video(self):
        self.output.write_bytes(b"previous video")
        with self.assertRaisesRegex(ValueError, "frame"):
            self.render("0,1,10,12\n")
        self.assertEqual(self.output.read_bytes(), b"previous video")
        self.assertEqual(set(self.csv.parent.iterdir()), {self.csv, self.output})
        self.cap.release.assert_called_once()
        self.writer.return_value.release.assert_called_once()

    def test_extra_csv_row_is_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "frame 2"):
            self.render("0,1,10,12\n1,0,0,0\n2,0,0,0\n")
        self.assertFalse(self.output.exists())
        self.cap.release.assert_called_once()
        self.writer.return_value.release.assert_called_once()

    def test_duplicate_ids_are_rejected_before_opening_output(self):
        with self.assertRaisesRegex(ValueError, "Frame"):
            self.render("0,1,10,12\n0,1,1,2\n")
        self.writer.assert_not_called()

    def test_missing_video_is_not_reported_as_success(self):
        self.cap.isOpened.return_value = False
        with self.assertRaisesRegex(OSError, "Cannot open video"):
            self.render("0,0,0,0\n1,0,0,0\n")
        self.writer.assert_not_called()

    def test_unavailable_writer_is_reported(self):
        self.writer.return_value.isOpened.return_value = False
        with self.assertRaisesRegex(OSError, "Cannot create video"):
            self.render("0,0,0,0\n1,0,0,0\n")
        self.cap.release.assert_called_once()
