# TrackNetV2

This PyTorch implementation tracks the shuttlecock in badminton videos. It predicts a heatmap per frame and exports `Frame,Visibility,X,Y`.

## Pretrained weights

**[Download model_best.pt from Google Drive](https://drive.google.com/file/d/1j7dbhtquq6A7W3qPqKMfxC0ot8GjL3dS/view?usp=drivesdk)** and save it as `models/model_best.pt`. Use the download button in Drive. Keep the file intact even if the preview shows a ZIP archive. The small `empty_model.pt` file in this repository is a placeholder.

| Check | Expected value |
| --- | --- |
| Model | TrackNetV2, 3 input frames, 2D |
| File size | 40,673,756 bytes |
| SHA-256 | `8700f178d5ead50c7872c76013f8fc21cc0b485436bf5756bb5a7dfd48a1a4d0` |

This compact checkpoint contains the learned model state and the parameters needed for inference and evaluation. To resume training, use the full `model_cur.pt` from your own training run.

Verify the download in PowerShell with `Get-FileHash .\models\model_best.pt -Algorithm SHA256` or on Linux with `sha256sum models/model_best.pt`.

## Environment

Run the commands from the repository root. Training, evaluation and prediction use an NVIDIA GPU with CUDA-enabled PyTorch. The Windows smoke test used Python 3.9.12 and PyTorch 2.2.1 with CUDA 11.8. Install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first, then install the remaining packages.

```shell
python -m pip install numpy pandas opencv-python Pillow matplotlib tqdm
python -c "import torch; print(torch.cuda.is_available())"
```

Check that the second command prints `True` before running the GPU scripts.

## Predict a video

Replace `test.mp4` with your video. You can skip dataset preparation for prediction. Quote paths containing spaces, for example `--video_file "D:\Badminton clips\test.mp4"` in PowerShell.

```shell
python predict.py --video_file test.mp4 --model_file models/model_best.pt --batch_size 1 --save_dir prediction
python show_trajectory.py --video_file test.mp4 --csv_file prediction/test_ball.csv --save_dir prediction
```

The first command writes `prediction/test_pred.mp4` and `prediction/test_ball.csv`. The second draws the trajectory in `prediction/test_traj.mp4`.

## Labeling tool

[Download `label_tool.py` from Google Drive](https://drive.google.com/file/d/1TsGwKVSIVOrMeGZO35G6E4fY92gdPkFz/view?usp=drivesdk). Use this file link in place of the old folder link in the [labeling guide](https://hackmd.io/CQmL6OKKSGKY9xUvU8n0iQ).

With OpenCV and pandas installed, run the following command from the folder containing the script and your video.

```shell
python label_tool.py 1_01_00.mp4
```

The tool uses `1_01_00_ball.csv` alongside the video. For training, place that CSV in the match's `csv/` folder as shown below.

### Does TrackNetV2 detect Hit, Land or Serve?

No. The labeling tool can record these annotations in the `Event` column. The [dataset loader](dataset.py) uses `Frame` to select images and `X`, `Y` and `Visibility` to build the target heatmaps. It ignores `Event`. The [prediction script](predict.py) outputs one row per frame with `Frame,Visibility,X,Y`.

## Prepare the training and test data

See the [dataset description](https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw). Set `data_dir` in `utils.py` if your root differs from the layout below. On Windows, use a raw string such as `data_dir = r"D:\Badminton data\TrackNetV2_Dataset"` or use forward slashes.

```text
TrackNetV2_Dataset/
├── train/
│   └── match1/
│       ├── video/
│       │   └── 1_01_00.mp4
│       ├── csv/
│       │   └── 1_01_00_ball.csv
│       └── frame/                 (generated)
│           └── 1_01_00/
│               ├── 0.png
│               ├── 1.png
│               └── ...
└── test/
    └── match1/                    (same layout)
```

Use one `match<number>` directory per match. Each video needs a matching `<rally>_ball.csv` with integer frame numbers starting at zero, one row per frame and the columns `Frame,Visibility,X,Y`. The earlier folder names `rally_video/` and `ball_trajectory/` also work. If both layouts exist, the loader prefers videos under `video/` and checks `csv/` first for each label file.

```shell
python preprocess.py
```

This extracts missing PNGs in both splits. Skip it if your frames are already prepared. If you replace a video, move the old rally's frame directory aside before extracting it again.

## Train

```shell
python train.py --num_frame 3 --epochs 30 --batch_size 1 --learning_rate 0.001 --save_dir exp
```

Increase the batch size if GPU memory allows. To continue a run, keep `exp/model_cur.pt` and specify the desired total number of epochs.

```shell
python train.py --epochs 60 --save_dir exp --resume_training
```

### Windows paths and cached indexes

- Use native paths with backslashes or forward slashes. Windows runs the data loaders in the main process to avoid spawning the training script recursively.
- If you see `cannot unpack non-iterable NoneType object` at `parse.parse`, make sure you are running the updated `dataset.py`. It uses `pathlib` to read the match and rally names.
- After changing the labels, moving data or upgrading an old index, move the generated `f*_s*_train.npz` and `f*_s*_test.npz` files out of the dataset root. The next run builds fresh indexes. Keep your PNGs, videos and CSV files. Use a fresh evaluation output directory when the indexes change.
- Run `python -m unittest discover -s tests -v` to check path handling and index creation on CPU without downloading the weights or dataset.

## Evaluate and inspect one rally

Run the first command on the train and test sets. The optional second command analyzes errors from the same output directory. The third displays one labeled rally, so replace its path with a directory that exists in your dataset.

```shell
python evaluation.py --batch_size 1 --model_file models/model_best.pt --save_dir models/eval
python evaluation.py --batch_size 1 --model_file models/model_best.pt --save_dir models/eval --analyze
python show_rally.py --frame_dir TrackNetV2_Dataset/test/match1/frame/1_01_00 --model_file models/model_best.pt --batch_size 1 --output_mode both --save_dir models/eval
```
