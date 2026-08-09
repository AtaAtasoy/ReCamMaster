import sys
import torch
import torch.nn as nn
from diffsynth import ModelManager, WanVideoReCamMasterPipeline, save_video, VideoData
import torch, os, imageio, argparse
from torchvision.transforms import v2
from einops import rearrange
import pandas as pd
import torchvision
from PIL import Image
import numpy as np
import json

def quat_wxyz_to_matrix(q):
    qw, qx, qy, qz = [float(v) for v in q]
    norm = np.linalg.norm([qw, qx, qy, qz])
    if norm <= 0:
        raise ValueError("Quaternion has zero norm")
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )


def load_tum_poses(path):
    values = np.loadtxt(path, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] == 8:
        values = values[:, 1:]
    if values.shape[1] != 7:
        raise ValueError(f"Expected TUM poses with 7 or 8 columns, got {values.shape}")

    c2ws = []
    for row in values:
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = row[:3]
        pose[:3, :3] = quat_wxyz_to_matrix(row[3:7])
        c2ws.append(pose)
    return np.stack(c2ws, axis=0)


def load_lifted_json_poses(path):
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    frames = sorted(payload.get("frames", []), key=lambda item: int(item.get("frame_index", 0)))
    if not frames:
        raise ValueError(f"No frames found in lifted trajectory JSON: {path}")

    c2ws = []
    for frame in frames:
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = np.asarray(frame["camera_position_world_xyz"], dtype=np.float32)
        quat = frame.get("quaternion_wxyz") or frame.get("source_quaternion_wxyz")
        pose[:3, :3] = quat_wxyz_to_matrix(quat)
        c2ws.append(pose)
    return np.stack(c2ws, axis=0)


def load_npz_poses(path):
    data = np.load(path)
    for key in ("data", "poses", "c2w", "c2ws"):
        if key in data:
            poses = np.asarray(data[key], dtype=np.float32)
            break
    else:
        raise ValueError(f"Pose NPZ must contain one of: data, poses, c2w, c2ws. Found: {list(data.files)}")
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected pose array with shape (N, 4, 4), got {poses.shape}")
    return poses


def load_pose_matrices(path, pose_format):
    if pose_format == "auto":
        suffix = os.path.splitext(path)[1].lower()
        if suffix == ".npz":
            pose_format = "npz"
        elif suffix == ".txt":
            pose_format = "tum"
        elif suffix == ".json":
            pose_format = "lifted_json"
        else:
            raise ValueError(f"Cannot infer pose format from extension: {path}")
    if pose_format == "npz":
        return load_npz_poses(path)
    if pose_format == "tum":
        return load_tum_poses(path)
    if pose_format == "lifted_json":
        return load_lifted_json_poses(path)
    raise ValueError(f"Unsupported pose format: {pose_format}")


def make_pose_embedding(c2ws, num_frames, translation_scale):
    target_pose_count = (num_frames - 1) // 4 + 1
    pose_indices = np.linspace(0, len(c2ws) - 1, target_pose_count).round().astype(int)
    sampled_c2ws = c2ws[pose_indices].copy()
    sampled_c2ws[:, :3, 3] *= translation_scale

    origin_inv = np.linalg.inv(sampled_c2ws[0])
    relative_poses = np.asarray([origin_inv @ c2w for c2w in sampled_c2ws], dtype=np.float32)
    pose_embedding = torch.as_tensor(relative_poses[:, :3, :], dtype=torch.bfloat16)
    return rearrange(pose_embedding, "b c d -> b (c d)")


class Camera(object):
    def __init__(self, c2w):
        c2w_mat = np.array(c2w).reshape(4, 4)
        self.c2w_mat = c2w_mat
        self.w2c_mat = np.linalg.inv(c2w_mat)

class TextVideoCameraDataset(torch.utils.data.Dataset):
    def __init__(self, base_path, metadata_path, args, max_num_frames=81, frame_interval=1, num_frames=81, height=480, width=832, is_i2v=False):
        if args.source_video_path:
            self.path = [args.source_video_path]
            self.text = [args.prompt]
        else:
            metadata = pd.read_csv(metadata_path)
            self.path = [os.path.join(base_path, "videos", file_name) for file_name in metadata["file_name"]]
            self.text = metadata["text"].to_list()
        
        self.max_num_frames = max_num_frames
        self.frame_interval = frame_interval
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.is_i2v = is_i2v
        self.args = args
        self.cam_type = self.args.cam_type
        self.custom_pose_embedding = None
        if self.args.camera_pose_path:
            c2ws = load_pose_matrices(self.args.camera_pose_path, self.args.camera_pose_format)
            self.custom_pose_embedding = make_pose_embedding(
                c2ws,
                num_frames=self.num_frames,
                translation_scale=self.args.camera_translation_scale,
            )
            
        self.frame_process = v2.Compose([
            v2.CenterCrop(size=(height, width)),
            v2.Resize(size=(height, width), antialias=True),
            v2.ToTensor(),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        
        
    def crop_and_resize(self, image):
        width, height = image.size
        scale = max(self.width / width, self.height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        return image


    def load_frames_using_imageio(self, file_path, max_num_frames, start_frame_id, interval, num_frames, frame_process):
        reader = imageio.get_reader(file_path)
        if reader.count_frames() < max_num_frames or reader.count_frames() - 1 < start_frame_id + (num_frames - 1) * interval:
            reader.close()
            return None
        
        frames = []
        first_frame = None
        for frame_id in range(num_frames):
            frame = reader.get_data(start_frame_id + frame_id * interval)
            frame = Image.fromarray(frame)
            frame = self.crop_and_resize(frame)
            if first_frame is None:
                first_frame = np.array(frame)
            frame = frame_process(frame)
            frames.append(frame)
        reader.close()

        frames = torch.stack(frames, dim=0)
        frames = rearrange(frames, "T C H W -> C T H W")

        if self.is_i2v:
            return frames, first_frame
        else:
            return frames


    def is_image(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        if file_ext_name.lower() in ["jpg", "jpeg", "png", "webp"]:
            return True
        return False
    

    def load_video(self, file_path):
        max_start_frame_id = self.max_num_frames - (self.num_frames - 1) * self.frame_interval
        if self.args.start_frame >= 0:
            start_frame_id = self.args.start_frame
            if start_frame_id > max_start_frame_id:
                raise ValueError(f"start_frame {start_frame_id} exceeds maximum valid start frame {max_start_frame_id}")
        elif max_start_frame_id <= 0:
            start_frame_id = 0
        else:
            start_frame_id = torch.randint(0, max_start_frame_id, (1,))[0]
        frames = self.load_frames_using_imageio(file_path, self.max_num_frames, start_frame_id, self.frame_interval, self.num_frames, self.frame_process)
        return frames


    def parse_matrix(self, matrix_str):
        rows = matrix_str.strip().split('] [')
        matrix = []
        for row in rows:
            row = row.replace('[', '').replace(']', '')
            matrix.append(list(map(float, row.split())))
        return np.array(matrix)


    def get_relative_pose(self, cam_params):
        abs_w2cs = [cam_param.w2c_mat for cam_param in cam_params]
        abs_c2ws = [cam_param.c2w_mat for cam_param in cam_params]

        cam_to_origin = 0
        target_cam_c2w = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, -cam_to_origin],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        abs2rel = target_cam_c2w @ abs_w2cs[0]
        ret_poses = [target_cam_c2w, ] + [abs2rel @ abs_c2w for abs_c2w in abs_c2ws[1:]]
        ret_poses = np.array(ret_poses, dtype=np.float32)
        return ret_poses


    def __getitem__(self, data_id):
        text = self.text[data_id]
        path = self.path[data_id]
        video = self.load_video(path)
        if video is None:
            raise ValueError(f"{path} is not a valid video.")
        num_frames = video.shape[1]
        assert num_frames == self.num_frames, (
            f"Loaded {num_frames} frames, expected {self.num_frames}."
        )
        data = {"text": text, "video": video, "path": path}

        if self.custom_pose_embedding is not None:
            data['camera'] = self.custom_pose_embedding
            return data

        # load camera
        tgt_camera_path = "./example_test_data/cameras/camera_extrinsics.json"
        with open(tgt_camera_path, 'r') as file:
            cam_data = json.load(file)

        cam_idx = list(range(num_frames))[::4]
        traj = [self.parse_matrix(cam_data[f"frame{idx}"][f"cam{int(self.cam_type):02d}"]) for idx in cam_idx]
        traj = np.stack(traj).transpose(0, 2, 1)
        c2ws = []
        for c2w in traj:
            c2w = c2w[:, [1, 2, 0, 3]]
            c2w[:3, 1] *= -1.
            c2w[:3, 3] /= 100
            c2ws.append(c2w)
        tgt_cam_params = [Camera(cam_param) for cam_param in c2ws]
        relative_poses = []
        for i in range(len(tgt_cam_params)):
            relative_pose = self.get_relative_pose([tgt_cam_params[0], tgt_cam_params[i]])
            relative_poses.append(torch.as_tensor(relative_pose)[:,:3,:][1])
        pose_embedding = torch.stack(relative_poses, dim=0)  # 21x3x4
        pose_embedding = rearrange(pose_embedding, 'b c d -> b (c d)')
        data['camera'] = pose_embedding.to(torch.bfloat16)
        return data
    

    def __len__(self):
        return len(self.path)

def parse_args():
    parser = argparse.ArgumentParser(description="ReCamMaster Inference")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./example_test_data",
        help="The path of the Dataset.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="./models/ReCamMaster/checkpoints/step20000.ckpt",
        help="Path to save the model.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="Path to save the results.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--cam_type",
        type=str,
        default=1,
    )
    parser.add_argument(
        "--source_video_path",
        type=str,
        default="",
        help="Optional single source video path; bypasses dataset metadata when set.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Prompt/caption used with --source_video_path.",
    )
    parser.add_argument(
        "--camera_pose_path",
        type=str,
        default="",
        help="Optional custom target camera path (.npz, TUM .txt, or lifted trajectory .json).",
    )
    parser.add_argument(
        "--camera_pose_format",
        type=str,
        default="auto",
        choices=["auto", "npz", "tum", "lifted_json"],
        help="Format of --camera_pose_path.",
    )
    parser.add_argument(
        "--camera_translation_scale",
        type=float,
        default=1.0,
        help="Scale applied to custom camera translations before relative pose embedding.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
    )
    parser.add_argument(
        "--width",
        type=int,
        default=832,
    )
    parser.add_argument(
        "--frame_interval",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--start_frame",
        type=int,
        default=-1,
        help="Source video start frame. Negative keeps the original random sampling.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=5.0,
    )
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()

    # 1. Load Wan2.1 pre-trained models
    model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    model_manager.load_models([
        "models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors",
        "models/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth",
        "models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth",
    ])
    pipe = WanVideoReCamMasterPipeline.from_model_manager(model_manager, device="cuda")

    # 2. Initialize additional modules introduced in ReCamMaster
    dim=pipe.dit.blocks[0].self_attn.q.weight.shape[0]
    for block in pipe.dit.blocks:
        block.cam_encoder = nn.Linear(12, dim)
        block.projector = nn.Linear(dim, dim)
        block.cam_encoder.weight.data.zero_()
        block.cam_encoder.bias.data.zero_()
        block.projector.weight = nn.Parameter(torch.eye(dim))
        block.projector.bias = nn.Parameter(torch.zeros(dim))

    # 3. Load ReCamMaster checkpoint
    state_dict = torch.load(args.ckpt_path, map_location="cpu")
    pipe.dit.load_state_dict(state_dict, strict=True)
    pipe.to("cuda")
    pipe.to(dtype=torch.bfloat16)

    output_dir = os.path.join(args.output_dir, f"cam_type{args.cam_type}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 4. Prepare test data (source video, target camera, target trajectory)
    dataset = TextVideoCameraDataset(
        args.dataset_path,
        os.path.join(args.dataset_path, "metadata.csv"),
        args,
        max_num_frames=args.num_frames,
        frame_interval=args.frame_interval,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=False,
        batch_size=1,
        num_workers=args.dataloader_num_workers
    )

    # 5. Inference
    for batch_idx, batch in enumerate(dataloader):
        target_text = batch["text"]
        source_video = batch["video"]
        target_camera = batch["camera"]

        video = pipe(
            prompt=target_text,
            negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
            source_video=source_video,
            target_camera=target_camera,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed, tiled=True
        )
        output_name = args.output_name or f"video{batch_idx}.mp4"
        if len(dataloader) > 1 and args.output_name:
            stem, ext = os.path.splitext(args.output_name)
            output_name = f"{stem}_{batch_idx}{ext or '.mp4'}"
        save_video(video, os.path.join(output_dir, output_name), fps=args.fps, quality=5)
