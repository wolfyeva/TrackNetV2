import os
from pathlib import Path
import cv2
import argparse
import numpy as np

import torch
from torch.utils.data import DataLoader

from tqdm import tqdm
from dataset import Badminton_Dataset
from utils import (frame_coordinates, frame_first_Gray, frame_first_RGB, get_model,
                   get_object_center, get_pred_type, loader_workers, rally_parts)

parser = argparse.ArgumentParser()
parser.add_argument('--model_file', type=str, default='models/model_best.pt')
parser.add_argument('--frame_dir', type=str, required=True)
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--tolerance', type=float, default=4)
parser.add_argument('--output_mode', type=str, default='frame', choices=['frame', 'heatmap', 'both'])
parser.add_argument('--save_dir', type=str, default='pred_result')
args = parser.parse_args()

model_file = args.model_file
frame_dir = args.frame_dir
batch_size = args.batch_size
tolerance = args.tolerance
output_mode = args.output_mode
save_dir = args.save_dir

checkpoint = torch.load(model_file, map_location='cpu', weights_only=True)
param_dict = checkpoint['param_dict']
model_name = param_dict['model_name']
num_frame = param_dict['num_frame']
input_type = param_dict['input_type']

match_dir, rally_id = rally_parts(frame_dir)
match_id = match_dir.name[len('match'):]
output_file = f'{save_dir}/m{match_id}_v{rally_id}.mp4'

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
 
# Load dataset
dataset = Badminton_Dataset(frame_dir=frame_dir, mode=input_type, num_frame=num_frame, slideing_step=num_frame)
data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=loader_workers(batch_size), drop_last=False)

# Load model
model = get_model(model_name, num_frame, input_type).cuda()
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

def read_frame(path):
    # cv2.imread on Windows can fail on Unicode file names.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'Cannot read frame: {path}')
    return image


# Video output configuration
FPS = 5
file_names = dataset.frame_files
h, w, _ = read_frame(file_names[0][0]).shape
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
if output_mode == 'both':
    out = cv2.VideoWriter(output_file, fourcc, FPS, (w*2, h))
else:
    out = cv2.VideoWriter(output_file, fourcc, FPS, (w, h))

data_prob = tqdm(data_loader)
for step, (i, x, y, c) in enumerate(data_prob):
    x = x.float().cuda() #(N, 3*F, H, W)
    with torch.no_grad():
        y_pred = model(x)
    x, y = x.detach().cpu().numpy(), frame_first_Gray(y.numpy(), input_type)
    x = frame_first_RGB(x, input_type)
    y_pred = y_pred.detach().cpu().numpy()
    h_pred = y_pred > 0.5
    y_pred = y_pred * 255.
    h_pred = h_pred * 255.
    y_pred = y_pred.astype('uint8')
    h_pred = h_pred.astype('uint8')
    
    for b in range(y.shape[0]):
        for f in range(num_frame):
            pred_visible = h_pred[b][f].any()
            gt_visible = y[b][f].any()
            pred_x, pred_y = get_object_center(h_pred[b][f])
            gt_x, gt_y = c[b][f] if gt_visible else (0, 0)
            # Match evaluation's distance test before resizing for display.
            pred_type = get_pred_type(
                pred_x, pred_y, int(gt_x), int(gt_y), tolerance,
                pred_has_ball=pred_visible, gt_has_ball=gt_visible,
            )
            cx_pred, cy_pred = frame_coordinates(pred_x, pred_y, w, h)
            cx, cy = frame_coordinates(gt_x, gt_y, w, h)
            if output_mode == 'frame':
                file_path = file_names[step*batch_size + b][f]
                img = read_frame(file_path)
                if pred_visible:
                    cv2.circle(img, (cx_pred, cy_pred), 5, (0, 0, 255), -1)
                if gt_visible:
                    cv2.circle(img, (cx, cy), 4, (218, 255, 51), -1)
                cv2.putText(img, pred_type, (40, 80), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3, cv2.LINE_AA)
            elif output_mode == 'heatmap':
                img = np.repeat(h_pred[b][f][:, :, None], 3, axis=2)
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                if pred_visible:
                    cv2.circle(img, (cx_pred, cy_pred), 5, (0, 0, 255), -1)
                if gt_visible:
                    cv2.circle(img, (cx, cy), 4, (218, 255, 51), -1)
                cv2.putText(img, pred_type, (40, 80), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3, cv2.LINE_AA)
            else: 
                # both
                file_path = file_names[step*batch_size + b][f]
                frame_id = Path(file_path).stem
                frame = read_frame(file_path)
                heatmap = np.repeat(y_pred[b][f][:, :, None], 3, axis=2)
                heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_AREA)
                
                if pred_visible:
                    cv2.circle(frame, (cx_pred, cy_pred), 3, (0, 0, 255), -1)
                    cv2.circle(heatmap, (cx_pred, cy_pred), 2, (0, 0, 255), -1)
                if gt_visible:
                    cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)
                    cv2.circle(heatmap, (cx, cy), 2, (0, 255, 0), -1)
                cv2.putText(frame, frame_id, (40, 80), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(heatmap, pred_type, (40, 80), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3, cv2.LINE_AA)
                img = cv2.hconcat([frame, heatmap])
            out.write(img)
    data_prob.set_description(f'Evaluation')

out.release()
