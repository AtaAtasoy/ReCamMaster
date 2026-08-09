# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The upstream ReCamMaster repo (`KlingAIResearch/ReCamMaster`, ICCV'25) vendored as a submodule of
the parent `agentic-cinematography` project. ReCamMaster re-shoots a single input video along a new
camera trajectory: a finetuned Wan2.1-T2V model (via a bundled copy of DiffSynth-Studio in
`diffsynth/`) is conditioned on the source video's VAE latents plus a per-frame camera pose
embedding. `diffsynth/` is a vendored snapshot of DiffSynth-Studio, not a pip dependency — the
ReCamMaster-specific parts of it are `diffsynth/pipelines/wan_video_recammaster.py` and the
`cam_encoder`/`projector` hooks in `diffsynth/models/wan_video_dit.py`.

The working tree carries **local modifications on top of upstream** (see "Local divergence"). Check
`git diff` before assuming any file matches the public repo or the README.

## Commands

```bash
# Setup (installs diffsynth from this tree; needs Rust/Cargo for extensions)
pip install -e .

# Preset-trajectory inference on the bundled example data (cam_type 1..10, see README table)
python inference_recammaster.py --cam_type 1

# Own data: a folder with videos/*.mp4 (>=81 frames each) + metadata.csv (file_name,text)
python inference_recammaster.py --cam_type 1 --dataset_path path/to/your/data

# Custom trajectory, single video — the path the parent pipeline uses
bash run_recammaster_with_custom_pose.sh \
  --source-video SRC.mp4 --camera-pose-path POSES.{npz,txt,json} \
  --output-dir OUT --ckpt-path models/ReCamMaster/checkpoints/step20000.ckpt \
  --prompt "..." [--camera-translation-scale 1.0] [--cuda-visible-devices 0] [--log-path LOG]

# Training (needs: pip install lightning pandas websockets)
python train_recammaster.py --task data_process --dataset_path .../MultiCamVideo-Dataset --output_path ./models \
  --text_encoder_path models/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth \
  --vae_path models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth --tiled --num_frames 81 --height 480 --width 832
python train_recammaster.py --task train --dataset_path recam_train_data --output_path ./models/train \
  --dit_path models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors --use_gradient_checkpointing

# Visualize a camera trajectory
python vis_cam.py
```

There is no test suite, linter, or CI in this repo.

`inference_recammaster.py` hardcodes the Wan2.1 model paths to `models/Wan-AI/Wan2.1-T2V-1.3B/...`
and always runs from the repo root — `run_recammaster_with_custom_pose.sh` `cd`s there for you.
`models/Wan-AI` and `models/ReCamMaster/checkpoints/step20000.ckpt` are symlinks into scratch
storage; `download_wan2.1.py` has been repointed at that scratch path too, so re-running it does not
repopulate `models/` in-tree. Check the symlinks resolve before blaming a load failure on the code.

## How camera conditioning works

Understanding an inference bug usually means following the pose through these three places:

1. **Pose → embedding** (`inference_recammaster.py`, `TextVideoCameraDataset`). Target c2w matrices
   are subsampled to `(num_frames - 1) // 4 + 1` latent frames (21 for 81 frames), made relative to
   the first pose, truncated to 3x4, and flattened to 12 numbers per latent frame → a
   `(21, 12)` bfloat16 tensor. Preset `--cam_type` poses additionally go through an axis
   permutation + `/100` unit conversion specific to the Unreal-rendered MultiCamVideo dataset;
   custom poses do **not** — they are used as-is, scaled only by `--camera_translation_scale`.
2. **Source video → latents** (`wan_video_recammaster.py`). The pipeline VAE-encodes the source
   video and concatenates it to the noisy target latents **along the frame axis**
   (`torch.cat([latents, source_latents], dim=2)`), so the DiT sees a 42-latent-frame sequence and
   only the first half is denoised/decoded. Training mirrors this (`tgt_latent_len = len // 2`,
   source half kept clean, loss on the target half only).
3. **Embedding → DiT** (`DiTBlock.forward` in `diffsynth/models/wan_video_dit.py`). Each block owns
   a zero-initialized `cam_encoder` (Linear 12→dim) and an identity-initialized `projector`; the
   camera embedding is repeated 2x along frames (target half + source half), broadcast over the
   spatial tokens, and added to the self-attention input. These two modules are created in
   `inference_recammaster.py` *after* loading Wan2.1 and before loading the ReCamMaster ckpt —
   they don't exist in the base Wan checkpoint. Training unfreezes exactly
   `cam_encoder`, `projector`, and `self_attn`.

## Local divergence from upstream

- `diffsynth/models/wan_video_dit.py` — upstream hardcodes the spatial broadcast to a 30x52 latent
  grid (i.e. 480x832 only). The local version derives `spatial_tokens` from the actual token count,
  so **non-480x832 resolutions work**. Keep this generic if you touch the block.
- `inference_recammaster.py` — most of the local delta. Adds custom-trajectory support
  (`--camera_pose_path`, `--camera_pose_format auto|npz|tum|lifted_json`,
  `--camera_translation_scale`), single-video mode bypassing `metadata.csv`
  (`--source_video_path` + `--prompt`), deterministic frame selection (`--start_frame`, default -1
  keeps upstream's random start), plus `--num_frames/--height/--width/--fps/--seed/--cfg_scale/
  --num_inference_steps/--output_name`. When a custom pose is given, the preset `cam_type` branch is
  skipped entirely (but `--cam_type` still names the output subdirectory `results/cam_type<N>/`).
- `run_recammaster_with_custom_pose.sh` — untracked wrapper, the integration surface for the parent
  project. It normalizes paths, sets `CUDA_VISIBLE_DEVICES`, forces `--start_frame 0`, and always
  writes `recammaster.mp4`.

The three accepted pose formats exist because different upstream producers feed this: `.npz` with a
key of `data|poses|c2w|c2ws` holding `(N,4,4)` c2w, TUM `.txt` (7 or 8 columns, quaternion **wxyz**,
not TUM's usual xyzw), and the parent project's lifted-trajectory `.json`
(`frames[].camera_position_world_xyz` + `quaternion_wxyz`).

## Constraints worth knowing before debugging

- `num_frames` must satisfy `N % 4 == 1` (the pipeline silently rounds up otherwise), and the source
  video must actually contain at least that many frames — `load_frames_using_imageio` returns `None`
  and inference raises "is not a valid video" if it doesn't.
- Custom pose files are resampled to the latent frame count with `np.linspace`, so a pose file of any
  length is accepted; a length mismatch with the video is not an error and will not be reported.
- Custom translations are in whatever units the producer used. If a re-shoot looks like it barely
  moves or flies off, `--camera-translation-scale` is the knob — the model was trained on metric-ish
  scene scale (the preset path divides Unreal centimetres by 100).
- The negative prompt is a hardcoded Chinese quality-negative string in `inference_recammaster.py`.

## Parent-project integration

`agentic-cinematography/bash-scripts/run_recammaster_for_gen3c_outputs*.sh` calls
`run_recammaster_with_custom_pose.sh` through `conda run -n recammaster` (its own env, distinct from
the parent's `monst3r`/`vista4d` envs), once per experiment folder, writing to
`<experiment>/recammaster/{output,recammaster.log,batch_run_metadata.json}`. Changing the wrapper's
flag names or its fixed `recammaster.mp4` output name breaks those callers.
