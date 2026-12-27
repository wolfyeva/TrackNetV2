# Training and evaluation

[Back to TrackNetV2](../README.md) · [Dataset layout](#dataset-layout) · [Train](#train) · [Evaluate](#evaluate)

To track an unlabeled video with the pretrained model, follow the [quick start](../README.md#quick-start). The steps below use labeled train and test splits.

## Tested environment

The Windows smoke test used Python 3.9.12, PyTorch 2.2.1 with CUDA 11.8 and an NVIDIA GeForce RTX 2070. The other installed versions were NumPy 1.26.4, OpenCV 4.8.1.78, pandas 1.4.2, Pillow 9.0.1, matplotlib 3.5.1 and tqdm 4.64.0. These versions describe that run. Other configurations have not been verified here.

## Dataset layout

See the [dataset description](https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw). Run all commands from the repository root. Set `data_dir` in [utils.py](../utils.py) if you use another location.

```text
TrackNetV2_Dataset/
├── train/
│   └── match1/
│       ├── video/1_01_00.mp4
│       ├── csv/1_01_00_ball.csv
│       └── frame/1_01_00/       (generated)
│           ├── 0.png
│           ├── 1.png
│           └── ...
└── test/
    └── match1/                  (same layout)
```

Use one `match<number>` directory per match. Each video needs a matching `<rally>_ball.csv` with one row per frame. Include `Frame`, `Visibility`, `X` and `Y` and start the integer frame numbers at zero. For manual annotations, see the [labeling tool](../README.md#labeling-tool).

The loader also accepts `rally_video/` and `ball_trajectory/`. If both layouts exist, it looks for MP4s in `video/` first and prefers `csv/` for each label file.

### Extract frames

```shell
python preprocess.py
```

This fills in missing PNGs for both splits. Skip it if the frames are ready. If you replace a video, move the old rally's frame directory aside before rerunning the command.

## Train

```shell
python train.py --num_frame 3 --epochs 30 --batch_size 1 --learning_rate 0.001 --save_dir exp
```

By default, `--input_type 2d` stacks RGB frames into channels. With `--input_type 3d`, the dataset keeps a separate frame axis. TrackNetV2 stacks those frames in the same RGB order before applying its 2D convolutions and restores the frame axis for the loss. Both layouts use the same model weights.

Start with a batch size of one and increase it if GPU memory allows. Keep `exp/model_cur.pt` to continue the run. Use `exp/model_best.pt` to evaluate the best checkpoint saved during training.

### Resume a run

To continue after 30 completed epochs, set `--epochs` to the new total, such as 60. It must exceed the number already completed. Specify `--batch_size` again to keep it at one. The default is 10.

```shell
python train.py --epochs 60 --batch_size 1 --save_dir exp --resume_training
```

The [training script](../train.py) saves `model_cur.pt` after evaluating each epoch. You can resume after the first epoch. If an older checkpoint lacks the last evaluation, the script evaluates the restored weights once before starting the next epoch. The compact download in the README lacks optimizer state and cannot resume a run.

## Evaluate

Use a **new output directory** for each checkpoint, dataset or tolerance setting. The evaluator reuses existing JSON files. Run the optional analysis with the same directory as the evaluation it analyzes.

```shell
python evaluation.py --batch_size 1 --model_file exp/model_best.pt --save_dir runs/eval-01
python evaluation.py --batch_size 1 --model_file exp/model_best.pt --save_dir runs/eval-01 --analyze
```

See `eval_res.json` for summary metrics and `eval_analysis.json` for individual results. To evaluate the downloaded checkpoint, pass `--model_file models/model_best.pt` and choose a fresh directory such as `runs/eval-02` for both commands.

### Inspect one rally

Replace the frame directory with a labeled rally in your dataset. The `both` option displays the input and the heatmap side by side.

```shell
python show_rally.py --frame_dir TrackNetV2_Dataset/test/match1/frame/1_01_00 --model_file exp/model_best.pt --batch_size 1 --output_mode both --save_dir runs/rally
```

## Windows paths and cached indexes

- Use a raw string for the dataset root, such as `data_dir = r"D:\Badminton data\TrackNetV2_Dataset"`. Forward slashes also work. Quote paths with spaces on the command line.
- If a traceback shows `parse.parse` in `dataset.py`, update your checkout. The current loader uses `pathlib` and runs in the main process on Windows.
- When you move a dataset, change labels or upgrade an old index, move the generated `f*_s*_train.npz` and `f*_s*_test.npz` files out of the dataset root. Keep videos, labels and frames in place. The next training or evaluation run builds new indexes.
- Run `python -m unittest discover -s tests -v` to check dataset loading without CUDA.
