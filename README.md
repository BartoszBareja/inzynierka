# Person recognition from gait: Kinect and motion capture

This repository contains the code written for my **engineering (BSc) thesis**: the applications used to record the data, the processing of the recordings, the gait features, the classification and the statistical analyses behind the results presented in the thesis.

The thesis compares two ways of measuring gait:

- **mocap**: an optical motion capture system (OptiTrack Motive, 3D markers, 120 Hz),
- **Kinect**: infrared video, from which the 2D skeleton is estimated by pose estimation models: RTMPose, ViTPose, ViTPose+ and Sapiens2.

Gait features are computed from the skeleton: joint angles, body segment lengths, heights and harmonics of the gait cycle. Classifiers (KNN, RF, SVM, MLP, LSTM, graph networks GCN / ST-GCN) use them to recognise the person (identification) and to check whether a sample belongs to the claimed person (verification, FAR/FRR, EER). Every pipeline evaluates three scenarios:

| scenario | training | test |
|---|---|---|
| `mocap -> mocap` | mocap | mocap |
| `kinect -> kinect` | Kinect | Kinect |
| `mocap -> kinect` | mocap | Kinect |

> **The data is not part of this repository.** The recordings (video and mocap) show the participants of the study and are personal (biometric) data, so they are not published. Neither are the files derived from them (points, features, per-person results) or the YOLO models fine-tuned on these recordings.

The thesis is written in Polish, so the plots produced by the code (titles, axis labels, file names) are in Polish as well. The code, the comments and this README are in English.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/BartoszBareja/inzynierka.git
cd inzynierka
uv sync                  # Python environment from uv.lock
./get_fastgait.sh        # FastPoseGait into Fastgait/
./download_models.sh     # weights of the pose models (RTMPose by default)
```

**`get_fastgait.sh`** downloads [FastPoseGait](https://github.com/KingJeHyeok/Fastgait) into `Fastgait/`, at the commit the project was developed with. `src/gcn_layers.py` takes the graph network layers from it. Only `src/pipelines/pipeline_gcn.py` and `src/pipelines/pipeline_fusion_extended.py` need them.

**`download_models.sh`** downloads the model weights. The YOLO26l-pose person detector is always downloaded, the pose models depend on the arguments:

```bash
./download_models.sh                     # RTMPose
./download_models.sh vitpose sapiens2    # the ones named: rtmpose, vitpose, vitpose_plus, sapiens2
./download_models.sh all                 # all of them (Sapiens2 alone is 6 GB)
```

| model | source | saved to |
|---|---|---|
| YOLO26l-pose | [ultralytics/assets](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-pose.pt) | `test_video/models/` |
| RTMPose-l (ONNX) | [OpenMMLab](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip) | `~/.cache/rtmlib/hub/checkpoints/` |
| ViTPose | [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple) | `~/.cache/huggingface/hub/` |
| ViTPose+ | [usyd-community/vitpose-plus-large](https://huggingface.co/usyd-community/vitpose-plus-large) | `~/.cache/huggingface/hub/` |
| Sapiens2 | [facebook/sapiens2-pose-1b](https://huggingface.co/facebook/sapiens2-pose-1b) | `~/.cache/huggingface/hub/` |

The script is optional: the code downloads any missing weights itself the first time a model is used. Sapiens2 has its own Meta license (not Apache/MIT), the other models have open source licenses. The terms are on the model pages.

Everything runs on an NVIDIA GPU (CUDA 13) when one is available. Every script in `src/pipelines/` has a `USE_CPU = True/False` switch at the top that forces the CPU.

## Input data

The code expects the data in this layout (paths relative to the project folder):

```
func_files/
├── users_files_kinect/        Kinect video (infrared 640x480, 30 fps)
│   └── personXX_takeYY.avi
└── users_files_mocap/         CSV export from Motive (120 Hz, marker set named after the joints)
    └── personXX_takeYY.csv
```

The file name identifies the person and the recording: `person04_take02` is person 4, recording 2. The class label is the person number, and the same recording has the same name in both modalities.

Everything the code computes goes to `processed_files/`:

| folder / file | contents |
|---|---|
| `users_files_mocap/` | 3D mocap points (filtered, 30 Hz) |
| `users_files_kinect_<model>/` | 2D Kinect points of every pose model |
| `cycles_mocap/`, `cycles_kinect_<model>/` | gait cycles, each rescaled to 0–100% |
| `results/pipeline_<name>_folds.csv` | results of every fold and classifier |
| `results/pipeline_<name>_time.txt` | start and end time of the run and its duration |

The plots (bar plots, FAR/FRR, ROC, Bland-Altman, ICC/Fisher) are saved as PNG files in the project folder.

## How to run

The scripts in `src/pipelines/` can be run from any folder, e.g. `uv run python pipelines/pipeline_angles.py`. The settings (pose models, random seed, CPU/GPU) are constants at the top of every file.

**1. Points: `src/pipelines/get_points.py`**

Processes the mocap exports and estimates the skeleton on the Kinect videos with the models listed in `GET_POINTS_MODELS`. This is the only step that uses the pose models, and the longest one, especially with Sapiens2.

**2. Classification: `src/pipelines/pipeline_*.py`**

Every pipeline finds the gait cycles, computes its features and evaluates the classifiers. It uses cross-validation over the recordings (`RepeatedStratifiedKFold`, 5 × 2, the same folds in every scenario). The pose models it runs on are set in `PIPELINE_POSE_MODELS`.

| pipeline | features | classifiers |
|---|---|---|
| `pipeline_angles.py` | 8 joint angles of the frames and of the gait cycles | KNN, RF, SVM, MLP, LSTM |
| `pipeline_angles_medians.py` | medians and means of the angles over a recording or a cycle | KNN, RF, SVM, MLP |
| `pipeline_body.py` | 10 segments and 2 heights of every frame / cycle | KNN, RF, SVM, MLP |
| `pipeline_body_medians.py` | medians and means of the segments and heights | KNN, RF, SVM, MLP |
| `pipeline_fft.py` | harmonics (FFT) of the mean gait cycle | KNN, RF, SVM, MLP, LSTM |
| `pipeline_fusion.py` | early fusion: angles, segments and heights in one vector | KNN, RF, SVM, MLP |
| `pipeline_fusion_extended.py` | `pipeline_fusion` with switches: late fusion, feature selection by ICC, mocap projected at an angle / with perspective, removal of correlated features, results as a function of the number of people and of training recordings | KNN, RF, SVM, MLP |
| `pipeline_gcn.py` | 2D skeleton (12 joints) of the frames or cycles | GCN, ST-GCN |

Results: `processed_files/results/pipeline_<name>_folds.csv` (balanced accuracy and EER of every fold, scenario and classifier) and the plots in the project folder.

**3. Agreement of the features between the modalities: `src/pipelines/*_stats.py`**

`angles_stats.py`, `angles_medians_stats.py`, `body_stats.py`, `body_medians_stats.py` and `fft_stats.py` compare the Kinect features with the mocap ones. They draw a Bland-Altman plot for every feature and an ICC plot (Kinect–mocap agreement) next to the Fisher score (how well the feature separates people). The pose model is set in `POSE_MODEL`.

## Recording applications (C#)

The two applications in `ColorBasics-WPF/` and `SignalR_Sender/` were used to record the Kinect data. The Python part does not use them: it works on the recorded `.avi` files.

**`ColorBasics-WPF/`** is a desktop application (WPF, .NET Framework 4.8) that records from a Kinect for Windows v1. It is based on the *ColorBasics* sample of the Kinect for Windows SDK 1.x and needs the SDK installed (the `KINECTSDK10_DIR` variable). After choosing the path (*Select Path*) and starting the recording (*Start Recording*) it saves:
- `<name>.avi`: the infrared image, 640×480, 30 fps, uncompressed (SharpAvi library from `lib/`). `src/pipelines/get_points.py` works on these files;
- `<name>_depth.avi`: the depth map as a grayscale image;
- `<name>.csv`: the Kinect SDK skeleton of every recorded frame (frame number, whether a skeleton was tracked, X/Y/Z of every joint).

The application also runs a SignalR server on port 8081 (`RecordingHub`), so the recording can be started and stopped remotely, without clicking in the window.

**`SignalR_Sender/`** is a console application (.NET 10) that controls the recording remotely. You enter the addresses of the computers running `ColorBasics-WPF`, the `start` command starts the recording on all of them at once, and the next `start` stops it. This way every connected computer starts and stops recording at the same moment, controlled from one place.

## Code structure

| file | role |
|---|---|
| `src/pipelines/` | the runnable pipelines, see [How to run](#how-to-run) |
| `src/data_prepare.py` | the processing steps: points (`get_points`), gait cycles, angles and proportions, windows, whole-recording features (medians, segments, heights, harmonics) |
| `src/models.py` | pose models: loading and estimating the 17 COCO keypoints of a frame (YOLO person detector + RTMPose / ViTPose / ViTPose+ / Sapiens2) |
| `src/video_data.py` | reading the Kinect videos and preparing the frames (normalization, CLAHE) |
| `src/mocap_data.py` | reading the Motive export, Butterworth filter, downsampling from 120 to 30 Hz |
| `src/coco_class.py` | definitions of the joints, angles and segments, 2D / 3D pose classes |
| `src/plane_test.py` | projection of the 3D mocap points onto the image plane of the camera (angle, perspective) |
| `src/load_files.py` | loading the features from folders into tables (recordings × features), standardization, scenarios |
| `src/stats.py` | ICC, Fisher score, verification (FAR/FRR, EER), saving the fold results, all the plots (labels in Polish) |
| `src/gcn_layers.py` | Keras layers wrapping the graph layers of FastPoseGait |
| `src/translator.py` | mocap → "Kinect-like points" translator (synchronization of the recordings and learning the mapping) |
| `src/draw.py` | drawing the estimated points on the videos, to evaluate the pose models |
| `src/fourier.py`, `src/median.py` | older versions of the harmonic and median features (the current ones are in `data_prepare.py`) |
| `src/pipeline_simple_angles.py`, `src/pipeline_lstm.py`, `src/pipeline_graph.py`, `src/medians.py`, `src/get_stats.py` | earlier experiments from before `src/pipelines/`, not maintained (may not work with the current code) |
| `test_video/` | choosing and fine-tuning the YOLO detector on infrared images (`yolo_train.py`, `validate.py`, `get_base_annotations.py`) |
| `ColorBasics-WPF/`, `SignalR_Sender/` | C# recording applications, see [Recording applications](#recording-applications-c) |
| `Fastgait/` | [FastPoseGait](https://github.com/KingJeHyeok/Fastgait), downloaded by `get_fastgait.sh` (not part of the repository) |
| `download_models.sh`, `get_fastgait.sh` | downloading the pose model weights and FastPoseGait |
