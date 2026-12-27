import os
from pathlib import Path
import cv2
import argparse
import numpy as np

import torch

from utils import HEIGHT, WIDTH, get_frame_unit, get_model, get_object_center

parser = argparse.ArgumentParser()
parser.add_argument('--video_file', type=str, required=True)
parser.add_argument('--model_file', type=str, default='models/model_best.pt')
parser.add_argument('--num_frame', type=int, default=3)
parser.add_argument('--batch_size', type=int, default=10)
parser.add_argument('--save_dir', type=str, default='pred_result')
args = parser.parse_args()

video_file = args.video_file
model_file = args.model_file
num_frame = args.num_frame
batch_size = args.batch_size
save_dir = args.save_dir

video_name = Path(video_file).stem
video_format = Path(video_file).suffix[1:].lower()
out_video_file = f'{save_dir}/{video_name}_pred.{video_format}'
out_csv_file = f'{save_dir}/{video_name}_ball.csv'

checkpoint = torch.load(model_file, map_location='cpu', weights_only=True)
param_dict = checkpoint['param_dict']
model_name = param_dict['model_name']
num_frame = param_dict['num_frame']
input_type = param_dict['input_type']

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
 
# Load model
model = get_model(model_name, num_frame, input_type).cuda()
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Video output configuration
if video_format == 'avi':
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')
elif video_format == 'mp4':
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
else:
    raise ValueError('Invalid video format.')

# Cap configuration
cap = cv2.VideoCapture(video_file)
fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = 0
if not cap.isOpened():
    raise OSError(f'Cannot open video: {video_file}')
ratio = h / HEIGHT
out = cv2.VideoWriter(out_video_file, fourcc, fps, (w, h))

if not out.isOpened():
    cap.release()
    raise OSError(f'Cannot create video: {out_video_file}')

f = open(out_csv_file, 'w')
try:
    f.write('Frame,Visibility,X,Y\n')
    while True:
        frame_queue = []
        for _ in range(num_frame * batch_size):
            success, frame = cap.read()
            if not success:
                break
            frame_queue.append(frame)
        count = len(frame_queue)
        if not count:
            break
        # Pad only the final group. Never seek before the start of a short clip.
        frame_queue.extend([frame_queue[-1]] * (-count % num_frame))
        x = get_frame_unit(frame_queue, num_frame)
        with torch.no_grad():
            y_pred = model(x.cuda())
        h_pred = (y_pred.cpu().numpy() > 0.5).astype('uint8') * 255
        h_pred = h_pred.reshape(-1, HEIGHT, WIDTH)
        for i in range(count):
            img = frame_queue[i].copy()
            cx_pred, cy_pred = get_object_center(h_pred[i])
            cx_pred, cy_pred = int(ratio*cx_pred), int(ratio*cy_pred)
            vis = 1 if cx_pred > 0 and cy_pred > 0 else 0
            f.write(f'{frame_count+i},{vis},{cx_pred},{cy_pred}\n')
            if cx_pred != 0 or cy_pred != 0:
                cv2.circle(img, (cx_pred, cy_pred), 5, (0, 0, 255), -1)
            out.write(img)
        frame_count += count
        print(f'Number of sampled frames: {frame_count}')
finally:
    f.close()
    cap.release()
    out.release()
print('Done.')
