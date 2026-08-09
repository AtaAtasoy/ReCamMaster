#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_recammaster_with_custom_pose.sh [options]

Options (used by agentic-cinematography pipeline):
  --source-video PATH             Source video to re-camera
  --camera-pose-path PATH         Target camera path (.npz, TUM .txt, or lifted trajectory .json)
  --output-dir PATH               Output directory
  --ckpt-path PATH                ReCamMaster checkpoint path
  --prompt TEXT                   Prompt/caption
  --num-frames INT                Source/output frame count (default: 81)
  --height INT                    Inference height (default: 480)
  --width INT                     Inference width (default: 832)
  --fps INT                       Saved video FPS (default: 30)
  --cfg-scale FLOAT               Classifier-free guidance scale (default: 5.0)
  --num-inference-steps INT       Diffusion steps (default: 50)
  --seed INT                      Random seed (default: 0)
  --camera-translation-scale VAL  Scale custom target translations (default: 1.0)
  --cuda-visible-devices VALUE    CUDA_VISIBLE_DEVICES value (e.g. 0)
  --log-path PATH                 If set, tee stdout/stderr into this file
  -h, --help                      Show this help
EOF
}

RECAMMASTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SOURCE_VIDEO=""
CAMERA_POSE_PATH=""
OUTPUT_DIR=""
CKPT_PATH=""
PROMPT=""
NUM_FRAMES="81"
HEIGHT="480"
WIDTH="832"
FPS="30"
CFG_SCALE="5.0"
NUM_INFERENCE_STEPS="50"
SEED="0"
CAMERA_TRANSLATION_SCALE="1.0"
CUDA_VISIBLE_DEVICES_VALUE=""
LOG_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-video)
      SOURCE_VIDEO="$2"
      shift 2
      ;;
    --camera-pose-path)
      CAMERA_POSE_PATH="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --ckpt-path)
      CKPT_PATH="$2"
      shift 2
      ;;
    --prompt)
      PROMPT="$2"
      shift 2
      ;;
    --num-frames)
      NUM_FRAMES="$2"
      shift 2
      ;;
    --height)
      HEIGHT="$2"
      shift 2
      ;;
    --width)
      WIDTH="$2"
      shift 2
      ;;
    --fps)
      FPS="$2"
      shift 2
      ;;
    --cfg-scale)
      CFG_SCALE="$2"
      shift 2
      ;;
    --num-inference-steps)
      NUM_INFERENCE_STEPS="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --camera-translation-scale)
      CAMERA_TRANSLATION_SCALE="$2"
      shift 2
      ;;
    --cuda-visible-devices)
      CUDA_VISIBLE_DEVICES_VALUE="$2"
      shift 2
      ;;
    --log-path)
      LOG_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${SOURCE_VIDEO// }" ]]; then
  echo "Missing required --source-video" >&2
  exit 2
fi
if [[ -z "${CAMERA_POSE_PATH// }" ]]; then
  echo "Missing required --camera-pose-path" >&2
  exit 2
fi
if [[ -z "${OUTPUT_DIR// }" ]]; then
  echo "Missing required --output-dir" >&2
  exit 2
fi
if [[ -z "${CKPT_PATH// }" ]]; then
  echo "Missing required --ckpt-path" >&2
  exit 2
fi

abspath() {
  python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1"
}

SOURCE_VIDEO="$(abspath "$SOURCE_VIDEO")"
CAMERA_POSE_PATH="$(abspath "$CAMERA_POSE_PATH")"
OUTPUT_DIR="$(abspath "$OUTPUT_DIR")"
CKPT_PATH="$(abspath "$CKPT_PATH")"
if [[ -n "${LOG_PATH// }" ]]; then
  LOG_PATH="$(abspath "$LOG_PATH")"
fi

if [[ -n "${CUDA_VISIBLE_DEVICES_VALUE// }" ]]; then
  export CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES_VALUE"
fi

mkdir -p "$OUTPUT_DIR"

cmd=(
  python inference_recammaster.py
  --source_video_path "$SOURCE_VIDEO"
  --camera_pose_path "$CAMERA_POSE_PATH"
  --ckpt_path "$CKPT_PATH"
  --output_dir "$OUTPUT_DIR"
  --prompt "$PROMPT"
  --num_frames "$NUM_FRAMES"
  --height "$HEIGHT"
  --width "$WIDTH"
  --fps "$FPS"
  --cfg_scale "$CFG_SCALE"
  --num_inference_steps "$NUM_INFERENCE_STEPS"
  --seed "$SEED"
  --start_frame 0
  --camera_translation_scale "$CAMERA_TRANSLATION_SCALE"
  --output_name "recammaster.mp4"
)

cd "$RECAMMASTER_DIR"

if [[ -n "${LOG_PATH// }" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  # shellcheck disable=SC2094
  ("${cmd[@]}") 2>&1 | tee "$LOG_PATH"
else
  "${cmd[@]}"
fi
