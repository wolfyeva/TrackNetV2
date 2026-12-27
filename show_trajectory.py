import argparse
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument('--video_file', type=str, required=True)
parser.add_argument('--csv_file', type=str, required=True)
parser.add_argument('--traj_len', type=int, default=8)
parser.add_argument('--save_dir', type=str, default='prediction')
args = parser.parse_args()
if args.traj_len < 1:
    parser.error('--traj_len must be positive')

video_file = args.video_file
csv_file = args.csv_file
traj_len = args.traj_len
save_dir = args.save_dir
video_name = Path(video_file).stem
Path(save_dir).mkdir(parents=True, exist_ok=True)
output_video_file = Path(save_dir) / f'{video_name}_traj.mp4'

# Read prediction result of the input video
labels = pd.read_csv(csv_file, encoding='utf8', usecols=['Frame', 'Visibility', 'X', 'Y']).sort_values('Frame')
if labels.empty or not np.array_equal(labels['Frame'], np.arange(len(labels))):
    raise ValueError('Expected consecutive Frame IDs starting at zero, one row per video frame.')
if not np.isin(labels['Visibility'], [0, 1]).all():
    raise ValueError('Visibility must be 0 or 1.')
points = labels[['Visibility', 'X', 'Y']].copy()
for column in ('X', 'Y'):
    values = pd.to_numeric(points[column], errors='coerce')
    points[column] = values.where(points['Visibility'] == 1, 0)
    if not np.isfinite(points[column]).all():
        raise ValueError('Visible detections require finite X and Y coordinates.')
print(f'total frames: {len(points)}')


def render(cap, out, points, traj_len):
    queue = deque(maxlen=traj_len)
    for i, (visible, x, y) in enumerate(points.itertuples(index=False, name=None)):
        success, frame = cap.read()
        if not success:
            raise ValueError(f'Cannot read video frame {i} of {len(points)} CSV rows.')
        # A missing detection still advances the trajectory by one frame.
        queue.appendleft((x, y) if visible else None)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for point in queue:
            if point is not None:
                px, py = point
                draw.ellipse((px - 2, py - 2, px + 2, py + 2), outline='yellow')
        out.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    if cap.read()[0]:
        raise ValueError(f'CSV only has {len(points)} rows, but video contains more frames.')


# Publish only a complete video. Close both handles before replacing files on Windows.
with TemporaryDirectory(dir=save_dir) as staging:
    pending = Path(staging) / output_video_file.name
    with ExitStack() as resources:
        cap = cv2.VideoCapture(video_file)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise OSError(f'Cannot open video: {video_file}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(pending), fourcc, fps, (w, h))
        resources.callback(out.release)
        if not out.isOpened():
            raise OSError(f'Cannot create video: {output_video_file}')
        render(cap, out, points, traj_len)
    pending.replace(output_video_file)
print('Done')
