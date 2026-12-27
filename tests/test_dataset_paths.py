"""CPU-only regression tests for the native dataset paths used by TrackNetV2."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from dataset import Badminton_Dataset
from utils import generate_frames, get_eval_statistic, get_frame_unit, get_num_frames, loader_workers, video_files


class DatasetPathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "羽球 data"

    def make_rally(self, split="train", labels="csv", videos="video"):
        match = self.root / split / "match12"
        frames = match / "frame" / "1_01_00"
        csv = match / labels / "1_01_00_ball.csv"
        video = match / videos / "1_01_00.mp4"
        for folder in (frames, csv.parent, video.parent):
            folder.mkdir(parents=True)
        # get_num_frames counts extracted PNGs and needs no video codec.
        video.touch()
        csv.write_text(
            "Frame,Visibility,X,Y\n"
            "0,1,12,8\n1,1,13,9\n2,1,14,10\n3,1,15,11\n",
            encoding="utf-8",
        )
        for index in range(4):
            Image.new("RGB", (256, 144), (index, 0, 0)).save(frames / f"{index}.png")
        return frames, csv, video

    def test_index_and_reload_both_directory_layouts(self):
        for split, labels, videos in (
            ("train", "csv", "video"),
            ("test", "ball_trajectory", "rally_video"),
        ):
            with self.subTest(labels=labels, videos=videos):
                frames, _, video = self.make_rally(split, labels, videos)
                (self.root / split / "desktop.ini").touch()
                (frames.parent / "Thumbs.db").touch()
                self.assertEqual(video_files(video.parent.parent), [video])
                self.assertEqual(get_num_frames(str(video)), 4)
                self.assertEqual(generate_frames(str(video)), 4)
                dataset = Badminton_Dataset(root_dir=str(self.root), split=split)
                self.assertEqual(len(dataset), 2)
                paths = dataset.frame_files[0]
                self.assertEqual([Path(p) for p in paths], [frames / f"{i}.png" for i in range(3)])
                self.assertEqual(get_eval_statistic(str(self.root), paths), {"12_1_01_00": 3})
                cached = Badminton_Dataset(root_dir=str(self.root), split=split)
                np.testing.assert_array_equal(cached.frame_files, dataset.frame_files)

    def test_repeated_loader_passes_do_not_rescale_stored_coordinates(self):
        self.make_rally()
        dataset = Badminton_Dataset(root_dir=str(self.root))
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        first = next(iter(loader))[3].numpy().copy()
        second = next(iter(loader))[3].numpy()
        # The fixture is half the network's width and height.
        np.testing.assert_allclose(first, [[[24, 16], [26, 18], [28, 20]]])
        np.testing.assert_array_equal(second, first)
        np.testing.assert_array_equal(dataset.coordinates[0], [[12, 8], [13, 9], [14, 10]])

    def test_video_tensor_matches_training_rgb_and_resize(self):
        frames, _, _ = self.make_rally()
        images = []
        for i in range(3):
            rgb = np.zeros((144, 256, 3), dtype=np.uint8)
            rgb[:, :100 + i, i] = 255
            Image.fromarray(rgb).save(frames / f"{i}.png")
            images.append(rgb[:, :, ::-1].copy())  # OpenCV video frames are BGR.
        expected = Badminton_Dataset(root_dir=self.root)[0][1]
        batch = get_frame_unit(images * 2, 3)
        np.testing.assert_array_equal(batch.numpy(), np.stack([expected, expected]).astype("float32"))

    def test_single_rally_without_train_split(self):
        frames, _, _ = self.make_rally("test", "ball_trajectory", "rally_video")
        for frame_dir in (str(frames) + os.sep, frames.as_posix() + "/"):
            with self.subTest(frame_dir=frame_dir):
                dataset = Badminton_Dataset(root_dir=str(self.root), frame_dir=frame_dir)
                self.assertGreater(len(dataset), 0)
                self.assertEqual(Path(dataset.frame_files[0][0]), frames / "0.png")
                self.assertFalse((self.root / "train").exists())
                self.assertFalse((self.root / "f3_s1_train.npz").exists())

    def test_moved_dataset_rebuilds_index(self):
        self.make_rally()
        Badminton_Dataset(root_dir=self.root)
        moved = self.root.rename(self.root.parent / "moved dataset")
        dataset = Badminton_Dataset(root_dir=moved)
        self.assertTrue(Path(dataset.frame_files[0, 0]).is_file())

    def test_windows_avoids_recursive_workers(self):
        self.assertEqual(loader_workers(2), 0 if os.name == "nt" else 2)

    def test_missing_labels_fail_before_writing_index(self):
        frames, csv, _ = self.make_rally()
        csv.unlink()
        for frame_dir in (None, str(frames)):
            with self.subTest(frame_dir=frame_dir):
                with self.assertRaises(FileNotFoundError):
                    Badminton_Dataset(root_dir=str(self.root), frame_dir=frame_dir)
                self.assertFalse((self.root / "f3_s1_train.npz").exists())


if __name__ == "__main__":
    unittest.main()
