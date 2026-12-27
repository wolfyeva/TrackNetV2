from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset

from utils import data_dir, label_path, match_dirs, rally_parts


class Badminton_Dataset(Dataset):
    def __init__(self, root_dir=data_dir, split='train', mode='2d', num_frame=3, slideing_step=1, frame_dir=None, debug=False):
        """Load a train/test split, or a single match/frame/rally directory."""
        self.HEIGHT = 288
        self.WIDTH = 512
        self.mag = 1
        self.sigma = 2.5

        self.root_dir = Path(root_dir)
        self.split = split
        self.mode = mode
        self.num_frame = num_frame
        self.slideing_step = slideing_step

        if frame_dir:
            # Showing one rally does not require a training set or its index.
            self.frame_files, self.coordinates, self.visibility = self._sequences([Path(frame_dir)])
            return

        cache = self.root_dir / f'f{num_frame}_s{slideing_step}_{split}.npz'
        self.frame_files = []
        if cache.is_file():
            with np.load(cache) as data:
                self.frame_files = data['filename']
                self.coordinates = data['coordinates']
                self.visibility = data['visibility']
        # An unsuccessful run or a moved dataset can leave unusable cached paths.
        if len(self.frame_files) == 0 or not Path(self.frame_files[0, 0]).is_file():
            self.frame_files, self.coordinates, self.visibility = self._sequences(self._get_rally_dirs())
            np.savez(cache, filename=self.frame_files, coordinates=self.coordinates, visibility=self.visibility)

        if debug:
            self.frame_files = self.frame_files[:256]
            self.coordinates = self.coordinates[:256]
            self.visibility = self.visibility[:256]

    def _get_rally_dirs(self):
        dirs = []
        for match in match_dirs(self.root_dir, self.split):
            frame_root = match / 'frame'
            if not frame_root.is_dir():
                raise FileNotFoundError(f'Missing {frame_root}. Run preprocess.py first.')
            dirs.extend(sorted(p for p in frame_root.iterdir() if p.is_dir()))
        return dirs

    def _sequences(self, dirs):
        filenames, coordinates, visibility = [], [], []
        for rally in tqdm(dirs):
            match, rally_id = rally_parts(rally)
            labels = pd.read_csv(label_path(match, rally_id), encoding='utf8').sort_values('Frame').fillna(0)
            # Store strings, not Path objects, so np.load never needs pickle.
            files = [str(rally / f'{i}.png') for i in labels['Frame']]
            present = [Path(path).is_file() for path in files]
            xy = labels[['X', 'Y']].to_numpy(dtype=np.float32)
            vis = labels['Visibility'].to_numpy(dtype=np.float32)
            for start in range(0, len(files) - self.num_frame + 1, self.slideing_step):
                end = start + self.num_frame
                if all(present[start:end]):
                    filenames.append(files[start:end])
                    coordinates.append(xy[start:end])
                    visibility.append(vis[start:end])

        if not filenames:
            raise ValueError(f'No complete {self.num_frame}-frame sequences found. '
                             'Check the numbered PNG files and the Frame column of the CSV.')
        return np.asarray(filenames), np.asarray(coordinates), np.asarray(visibility)

    def _get_heatmap(self, cx, cy, visible):
        if not visible:
            return np.zeros((1, self.HEIGHT, self.WIDTH)) if self.mode == '2d' else np.zeros((1, 1, self.HEIGHT, self.WIDTH))
        x, y = np.meshgrid(np.linspace(1, self.WIDTH, self.WIDTH), np.linspace(1, self.HEIGHT, self.HEIGHT))
        heatmap = ((y - (cy + 1))**2) + ((x - (cx + 1))**2)
        heatmap[heatmap <= self.sigma**2] = 1.
        heatmap[heatmap > self.sigma**2] = 0.
        heatmap = heatmap * self.mag
        return heatmap.reshape(1, self.HEIGHT, self.WIDTH) if self.mode == '2d' else heatmap.reshape(1, 1, self.HEIGHT, self.WIDTH)

    def __len__(self):
        return len(self.frame_files)

    def __getitem__(self, idx):
        frame_file = self.frame_files[idx]
        coors = self.coordinates[idx].astype(np.float32, copy=True)
        vis = self.visibility[idx]

        # Get the resize scaler
        with Image.open(frame_file[0]) as first:
            w, h = first.size
        h_ratio, w_ratio = h / self.HEIGHT, w / self.WIDTH

        # Transform the coordinate
        coors[:, 0] = coors[:, 0] / w_ratio
        coors[:, 1] = coors[:, 1] / h_ratio

        if self.mode == '2d':
            frames = np.array([]).reshape(0, self.HEIGHT, self.WIDTH)
            heatmaps = np.array([]).reshape(0, self.HEIGHT, self.WIDTH)

            for i in range(self.num_frame):
                with Image.open(frame_file[i]) as src:
                    img = np.asarray(src.convert('RGB').resize((self.WIDTH, self.HEIGHT)))
                img = np.moveaxis(img, -1, 0)
                frames = np.concatenate((frames, img), axis=0)
                heatmap = self._get_heatmap(int(coors[i][0]), int(coors[i][1]), vis[i])
                heatmaps = np.concatenate((heatmaps, heatmap), axis=0)        
        else:
            frames = np.array([]).reshape(3, 0, self.HEIGHT, self.WIDTH)
            heatmaps = np.array([]).reshape(1, 0, self.HEIGHT, self.WIDTH)

            for i in range(self.num_frame):
                with Image.open(frame_file[i]) as src:
                    img = np.asarray(src.convert('RGB').resize((self.WIDTH, self.HEIGHT)))
                img = np.moveaxis(img, -1, 0) 
                img = img.reshape(3, 1, self.HEIGHT, self.WIDTH)
                frames = np.concatenate((frames, img), axis=1)
                heatmap = self._get_heatmap(int(coors[i][0]), int(coors[i][1]), vis[i])
                heatmaps = np.concatenate((heatmaps, heatmap), axis=1)
        
        frames /= 255.
        return idx, frames, heatmaps, coors
