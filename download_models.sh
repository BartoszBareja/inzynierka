#!/usr/bin/env bash
# Downloads the weights of the pose models (they are not in the repository) to where src/models.py looks for them:
#   YOLO26l-pose (person detector of every model, always)  -> test_video/models/yolo26l-pose.pt
#   rtmpose        RTMPose-l, ONNX, run by rtmlib          -> ~/.cache/rtmlib/hub/checkpoints/
#   vitpose        usyd-community/vitpose-base-simple      -> ~/.cache/huggingface/hub/
#   vitpose_plus   usyd-community/vitpose-plus-large       -> ~/.cache/huggingface/hub/
#   sapiens2       facebook/sapiens2-pose-1b (6 GB)        -> ~/.cache/huggingface/hub/
# The links are the same as in src/models.py (YOLO_POSE, RTMPOSE_ONNX, VITPOSE, VITPOSE_PLUS, SAPIENS2).
# Without this script the code downloads every model itself on its first use.
#
# Usage (after uv sync):  ./download_models.sh                     RTMPose (+ YOLO)
#                         ./download_models.sh vitpose sapiens2    the models named (+ YOLO)
#                         ./download_models.sh all                 every model
set -euo pipefail
cd "$(dirname "$0")"

YOLO_URL="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-pose.pt"
RTMPOSE_URL="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip"
declare -A HUGGING_FACE=(
    [vitpose]="usyd-community/vitpose-base-simple"
    [vitpose_plus]="usyd-community/vitpose-plus-large"
    [sapiens2]="facebook/sapiens2-pose-1b"
)

models=("$@")
[ ${#models[@]} -eq 0 ] && models=(rtmpose)
[[ " ${models[*]} " == *" all "* ]] && models=(rtmpose vitpose vitpose_plus sapiens2)

if [ -f test_video/models/yolo26l-pose.pt ]; then
    echo "yolo26l-pose: already in test_video/models"
else
    echo "yolo26l-pose: downloading"
    mkdir -p test_video/models
    curl -L --fail --progress-bar -o test_video/models/yolo26l-pose.pt "$YOLO_URL"
fi

for model in "${models[@]}"; do
    case "$model" in
        rtmpose)
            echo "rtmpose: downloading (skipped if already there)"
            # rtmlib downloads the zip and unpacks the .onnx into its own cache, where load_rtmpose looks for it
            uv run --no-sync python -c "from rtmlib.tools.file import download_checkpoint; print(download_checkpoint('$RTMPOSE_URL'))"
            ;;
        vitpose | vitpose_plus | sapiens2)
            echo "$model: downloading ${HUGGING_FACE[$model]} (skipped if already there)"
            uv run --no-sync hf download "${HUGGING_FACE[$model]}" > /dev/null
            ;;
        *)
            echo "unknown model: $model (available: rtmpose, vitpose, vitpose_plus, sapiens2, all)" >&2
            exit 1
            ;;
    esac
done
echo "done"
