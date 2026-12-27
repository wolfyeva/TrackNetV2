"""CPU regressions for the mapping between heatmap and original frame pixels."""

import runpy
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from utils import HEIGHT, WIDTH, frame_coordinates


class CoordinateTests(unittest.TestCase):
    def test_frame_coordinates(self):
        for size, expected in [
            ((640, 480), (480, 120)),    # 4:3
            ((720, 1280), (540, 320)),   # portrait
            ((1920, 1080), (1440, 270)), # 16:9
            ((256, 144), (192, 36)),     # smaller than the model input
        ]:
            with self.subTest(size=size):
                self.assertEqual(frame_coordinates(384, 72, *size), expected)
                self.assertEqual(frame_coordinates(0, 0, *size), (0, 0))

    def run_script(self, name, args, points, output, input_type="2d"):
        """Use fixed model outputs without requiring a GPU, checkpoint or codec."""
        maps = torch.zeros(1, len(points), HEIGHT, WIDTH)
        for i, point in enumerate(points):
            if point is not None:
                x, y = point
                maps[0, i, y, x] = 1
        params = dict(model_name="TrackNetV2", num_frame=len(points), input_type=input_type)
        script = str(Path(__file__).resolve().parents[1] / name)
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", [script, *args, "--save_dir", str(output)]))
            stack.enter_context(patch("torch.load", return_value=dict(param_dict=params, model_state_dict={})))
            stack.enter_context(patch.object(torch.Tensor, "cuda", lambda self: self))
            stack.enter_context(patch("utils.loader_workers", return_value=0))
            model = stack.enter_context(patch("utils.get_model")).return_value.cuda.return_value
            model.return_value = maps.unsqueeze(1) if input_type == "3d" else maps
            video_writer = stack.enter_context(patch("cv2.VideoWriter"))
            writer = video_writer.return_value
            runpy.run_path(script, run_name="__main__")
            self.assertEqual(writer.write.call_count, len(points))
            return video_writer.call_args.args[2]

    def test_portrait_csv_includes_origin_and_missing_frame(self):
        with tempfile.TemporaryDirectory() as tmp, patch("cv2.VideoCapture") as capture:
            frame = np.zeros((1280, 720, 3), dtype=np.uint8)
            capture.return_value.get.side_effect = {
                cv2.CAP_PROP_FRAME_WIDTH: 720, cv2.CAP_PROP_FRAME_HEIGHT: 1280, cv2.CAP_PROP_FPS: 29.97,
            }.get
            capture.return_value.read.side_effect = [(True, frame)] * 3 + [(False, None)] * 2
            fps = self.run_script("predict.py", ["--video_file", "clip.mp4"], [(384, 72), (0, 0), None], tmp)
            self.assertEqual(fps, 29.97)
            self.assertEqual((Path(tmp) / "clip_ball.csv").read_text().splitlines(), [
                "Frame,Visibility,X,Y", "0,1,540,320", "1,1,0,0", "2,0,0,0",
            ])

    def test_rally_uses_model_tolerance_and_original_frame_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            match = Path(tmp) / "match1"
            frames = match / "frame" / "01"
            frames.mkdir(parents=True)
            (match / "csv").mkdir()
            (match / "csv" / "01_ball.csv").write_text(
                "Frame,Visibility,X,Y\n0,1,320,240\n1,1,320,240\n2,0,320,240\n"
            )
            for i in range(3):
                Image.new("RGB", (640, 480)).save(frames / f"{i}.png")
            # The first two predictions are 4 and 5 heatmap pixels from (256, 144).
            for layout in ("2d", "3d"):
                with self.subTest(layout=layout), patch("cv2.circle") as circle, patch("cv2.putText") as label:
                    self.run_script("show_rally.py", ["--frame_dir", str(frames), "--tolerance", "4"],
                                    [(260, 144), (261, 144), None], tmp, input_type=layout)
                    self.assertEqual([call.args[1] for call in label.call_args_list], ["TP", "FP1", "TN"])
                    self.assertEqual([call.args[1] for call in circle.call_args_list],
                                     [(325, 240), (320, 240), (326, 240), (320, 240)])


if __name__ == "__main__":
    unittest.main()
