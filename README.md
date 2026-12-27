# TrackNetV2

[![CPU tests](https://github.com/wolfyeva/TrackNetV2/actions/workflows/cpu-tests.yml/badge.svg?branch=main)](https://github.com/wolfyeva/TrackNetV2/actions/workflows/cpu-tests.yml)

Track a badminton shuttlecock with PyTorch. Given an MP4 or AVI video, TrackNetV2 writes an annotated video and a CSV with one row per frame.

[Quick start](#quick-start) · [Pretrained weights](#pretrained-weights) · [Example CSV](examples/rally_ball.csv) · [Training and evaluation](docs/training.md) · [Labeling tool](#labeling-tool)

![Predicted path in image coordinates. The shuttlecock was detected in frames 0 through 55 of a 61-frame clip.](docs/trajectory.svg)

The plot shows model predictions from a single clip. The five frames without a detection are kept in the CSV. This example illustrates the output format and does not measure accuracy.

Video inference now uses the same RGB channel order and image resizing as training. Running the same checkpoint may give different predictions from the earlier example above.

## Quick start

You need an NVIDIA GPU and a CUDA-enabled build of PyTorch for prediction. Use an MP4 or AVI video. TrackNetV2 maps each axis back to the original frame dimensions, including for 4:3 and portrait videos.

### 1. Set up the environment

```shell
git clone https://github.com/wolfyeva/TrackNetV2.git
cd TrackNetV2
```

In a fresh Python environment, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) for your GPU. Install the remaining packages and check that Python can see the GPU.

```shell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The check should print `True`. See the [tested environment](docs/training.md#tested-environment) if you need a version reference.

### 2. Download the checkpoint

[Download **model_best.pt**](https://drive.google.com/file/d/1j7dbhtquq6A7W3qPqKMfxC0ot8GjL3dS/view?usp=drivesdk) and save it as `models/model_best.pt`. Keep it as a single file even if Drive shows an archive preview.

### 3. Track a video

Put a video named `rally.mp4` in the repository root. Prediction does not require a labeled dataset. Run this command from the same directory.

```shell
python predict.py --video_file rally.mp4 --batch_size 1 --save_dir prediction
```

| Output | Contents |
| --- | --- |
| `prediction/rally_pred.mp4` | A red marker at each predicted position |
| `prediction/rally_ball.csv` | Zero-based frame index, detection flag and pixel coordinates |

To draw the recent trajectory, run the following command. It creates `prediction/rally_traj.mp4`.

```shell
python show_trajectory.py --video_file rally.mp4 --csv_file prediction/rally_ball.csv --save_dir prediction
```

If your video is named `match.mp4`, use `prediction/match_ball.csv` in the second command. Quote paths that contain spaces.

## Reading the CSV

These consecutive rows from the [example CSV](examples/rally_ball.csv) show the transition from a detection to a missing detection.

```csv
Frame,Visibility,X,Y
54,1,830,405
55,1,830,405
56,0,0,0
57,0,0,0
```

When `Visibility` is `1`, `X` and `Y` give the predicted center in pixels, measured right and down from the upper-left corner. When `Visibility` is `0`, ignore the coordinate fields. A detection at the origin is recorded as `1,0,0` in the last three columns.

The trajectory renderer sorts rows by `Frame` and requires one row per video frame, starting at zero. It checks that visible coordinates are finite and leaves any previous output video in place if the CSV and video lengths differ.

## Pretrained weights

The [three-frame checkpoint](https://drive.google.com/file/d/1j7dbhtquq6A7W3qPqKMfxC0ot8GjL3dS/view?usp=drivesdk) contains the model state and the parameters for inference and evaluation. To resume training, use a full checkpoint from your own run.

- Size is **40,673,756 bytes**.
- SHA-256 is `8700f178d5ead50c7872c76013f8fc21cc0b485436bf5756bb5a7dfd48a1a4d0`.

Check the download with `Get-FileHash .\models\model_best.pt -Algorithm SHA256` in PowerShell or `sha256sum models/model_best.pt` on Linux.

## Labeling tool

[Download label_tool.py](https://drive.google.com/file/d/1TsGwKVSIVOrMeGZO35G6E4fY92gdPkFz/view?usp=drivesdk). This single-file download replaces the old folder link in the [labeling guide](https://hackmd.io/CQmL6OKKSGKY9xUvU8n0iQ).

Run `python label_tool.py 1_01_00.mp4` from the directory containing the script and the video. See [dataset preparation](docs/training.md#dataset-layout) for where to put `1_01_00_ball.csv`.

### Does TrackNetV2 detect Hit, Land or Serve?

No. The tool can record an `Event` annotation. The [dataset loader](dataset.py) uses the coordinates and visibility to build a heatmap for each frame. The [prediction script](predict.py) exports only `Frame,Visibility,X,Y`.

## Windows paths and cached indexes

Windows paths can use either slash. If you see a `parse.parse` error, update to the latest `dataset.py`. When moving a dataset or changing labels, [rebuild the generated indexes](docs/training.md#windows-paths-and-cached-indexes).

## Tests and support

Every push runs the [CPU test suite](.github/workflows/cpu-tests.yml) on Ubuntu and Windows with Python 3.12. It checks dataset paths, video preprocessing, coordinate mapping, trajectory rendering, model input layouts and training recovery. The tests use synthetic data and need no GPU, videos or pretrained weights.

To run the same checks locally, use a fresh Python 3.12 environment. If you already have the dependencies from the quick start, skip the install commands and run the last line.

```shell
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

For training, resuming or evaluating a model, see the [training guide](docs/training.md). For a bug report, [open an issue](https://github.com/wolfyeva/TrackNetV2/issues/new) with your OS, Python and PyTorch versions, the command, and the full error. Remove private paths or identifiers first.
