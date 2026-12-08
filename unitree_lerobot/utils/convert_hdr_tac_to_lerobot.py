"""
Convert HDR_TAC_DATASET (unitree data.json episodes with custom 32x32 tactile boards) to LeRobot.

Only the custom tactile boards listed in CUSTOM_TACTILE_SENSORS (constants.py) are kept; Inspire hand tactile is dropped. Each board is cut into
its patches (A_thick, A_medium, A_thin, B_thick, B_medium, B_thin; see tactile_sensor/board_code/patch_map.py)
and stored in one of two forms, chosen with --tactile-mode:

  image : observation.tactiles.<sensor>.<patch>  dtype=image  (3, h, w)   raw value / 255, gray -> RGB
  value : observation.tactiles.<sensor>.<patch>  dtype=float32 (h*w,)     raw ADC values, row-major
  state : no tactile keys; the same raw values are appended to observation.state
          (26 joints + all patch cells in CUSTOM_TACTILE_PATCHES order), names "<sensor>.<patch>.r<row>c<col>"

Values are the raw sensor readings (integers 0-255, pressing LOWERS the value); no baseline is removed.

Other features: observation.state / action (26: arms 7+7, Inspire hands 6+6), observation.images.cam_left_high
(color_0) and observation.images.cam_third (color_4) as video, language tokens, and task_category (int64 index
of the task folder; its names list gives the label of each index).
task (language goal) = --goal if given, else the task label. A task can be relabelled with folder=label.
Patch layout comes from CUSTOM_TACTILE_PATCHES in constants.py (robot_type Unitree_G1_Inspire_HDRTac).

Usage (lerobot conda env, from the repo root):
PYTHONPATH=unitree_lerobot/lerobot:. python unitree_lerobot/utils/convert_hdr_tac_to_lerobot.py \
    --raw-dir /media/eunju/KIAT/eunju/HDR_TAC_DATASET --tasks pvc1 pcv7=pvc7 steel7 \
    --goal "Pick up the bottle, shake it, and sort it according to its contents." \
    --tactile-mode image --repo-id eunjuri/hdr_tac_dataset_image \
    --root /media/eunju/KIAT/eunju/lerobot_datasets/hdr_tac_dataset_image
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import tqdm

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from unitree_lerobot.utils.constants import CUSTOM_TACTILE_PATCHES, CUSTOM_TACTILE_SENSORS, ROBOT_CONFIGS

ROBOT = "Unitree_G1_Inspire_HDRTac"
PARTS = ["left_arm", "right_arm", "left_ee", "right_ee"]
CAMS = {"color_0": "cam_left_high", "color_4": "cam_third"}
SENSORS = {s: s for s in CUSTOM_TACTILE_SENSORS}  # json key -> board (both boards share one layout)
PATCH_ORDER = list(CUSTOM_TACTILE_PATCHES)
LANG_MAX_LEN = 96  # byte-level; long enough for a full-sentence goal


def tokenize(text):
    b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)[:LANG_MAX_LEN]
    tokens = np.zeros(LANG_MAX_LEN, np.int32)
    tokens[: len(b)] = b
    attn = np.zeros(LANG_MAX_LEN, np.int8)
    attn[: len(b)] = 1
    return tokens, attn


def build_features(patches, mode, categories):
    motors = ROBOT_CONFIGS[ROBOT].motors
    assert len(motors) == 26
    features = {
        "observation.state": {"dtype": "float32", "shape": (26,), "names": [motors]},
        "action": {"dtype": "float32", "shape": (26,), "names": [motors]},
        "observation.language.tokens": {"dtype": "int32", "shape": (LANG_MAX_LEN,), "names": ["seq"]},
        "observation.language.attention_mask": {"dtype": "int8", "shape": (LANG_MAX_LEN,), "names": ["seq"]},
        "task_category": {"dtype": "int64", "shape": (1,), "names": [categories]},
    }
    for cam in CAMS.values():
        features[f"observation.images.{cam}"] = {
            "dtype": "video", "shape": (3, 480, 640), "names": ["channels", "height", "width"]}
    tactile_state_names = []
    for sensor, board in SENSORS.items():
        for name in PATCH_ORDER:
            r0, r1, c0, c1 = patches[board][name]
            h, w = r1 - r0, c1 - c0
            key = f"observation.tactiles.{sensor}.{name}"
            if mode == "state":
                tactile_state_names += [f"{sensor}.{name}.r{r}c{c}" for r in range(r0, r1) for c in range(c0, c1)]
            elif mode == "image":
                features[key] = {"dtype": "image", "shape": (3, h, w), "names": ["channels", "height", "width"]}
            else:
                features[key] = {"dtype": "float32", "shape": (h * w,),
                                 "names": [[f"r{r}c{c}" for r in range(r0, r1) for c in range(c0, c1)]]}
    if mode == "state":
        names = list(motors) + tactile_state_names
        features["observation.state"] = {"dtype": "float32", "shape": (len(names),), "names": [names]}
    return features


def load_episode(ep_dir, patches, mode):
    with open(os.path.join(ep_dir, "data.json")) as f:
        frames = json.load(f)["data"]
    out = {
        "observation.state": np.array([np.concatenate([fr["states"][p]["qpos"] for p in PARTS]) for fr in frames],
                                      np.float32),
        "action": np.array([np.concatenate([fr["actions"][p]["qpos"] for p in PARTS]) for fr in frames], np.float32),
    }
    for src, cam in CAMS.items():
        imgs = []
        for fr in frames:
            img = cv2.imread(os.path.join(ep_dir, fr["colors"][src]))
            if img is None:
                raise RuntimeError(f"cannot read {src} in {ep_dir}")
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        out[f"observation.images.{cam}"] = imgs
    for sensor, board in SENSORS.items():
        boards = []
        for fr in frames:
            rel = (fr.get("tactiles") or {}).get(sensor)
            if not rel:
                raise RuntimeError(f"{sensor} missing in {ep_dir}")
            arr = np.load(os.path.join(ep_dir, rel), allow_pickle=False).astype(np.float32)
            assert arr.shape == (32, 32), arr.shape
            boards.append(arr)
        boards = np.stack(boards)
        for name in PATCH_ORDER:
            r0, r1, c0, c1 = patches[board][name]
            p = boards[:, r0:r1, c0:c1]
            key = f"observation.tactiles.{sensor}.{name}"
            if mode == "image":
                g = (np.clip(p, 0, 255) / 255.0).astype(np.float32)
                out[key] = list(np.repeat(g[..., None], 3, axis=-1))  # (h, w, 3)
            else:
                out[key] = p.reshape(len(frames), -1)
    if mode == "state":  # same order as build_features: sensors, then patches
        tac = [out.pop(f"observation.tactiles.{s}.{n}") for s in SENSORS for n in PATCH_ORDER]
        out["observation.state"] = np.concatenate([out["observation.state"]] + tac, axis=1).astype(np.float32)
    return out, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", required=True, help="task folders, optionally folder=label")
    ap.add_argument("--goal", default=None, help="language goal used for every episode (default: task label)")
    ap.add_argument("--tactile-mode", choices=["image", "value", "state"], required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--max-episodes", type=int, default=None, help="only convert the first N (for testing)")
    args = ap.parse_args()

    patches = {b: CUSTOM_TACTILE_PATCHES for b in SENSORS.values()}
    tasks = [t.split("=", 1) if "=" in t else (t, t) for t in args.tasks]  # (folder, label)
    categories = [label for _, label in tasks]

    episodes = [(label, os.path.join(args.raw_dir, folder, e)) for folder, label in tasks
                for e in sorted(os.listdir(args.raw_dir / folder))
                if os.path.isfile(os.path.join(args.raw_dir, folder, e, "data.json"))]
    episodes = episodes[: args.max_episodes]
    print(f"{len(episodes)} episodes from {args.tasks}")

    if args.root.exists():
        shutil.rmtree(args.root)
    features = build_features(patches, args.tactile_mode, categories)
    dataset = LeRobotDataset.create(repo_id=args.repo_id, root=args.root, fps=30, robot_type=ROBOT,
                                    features=features, use_videos=True, tolerance_s=0.0001,
                                    image_writer_processes=10, image_writer_threads=5)

    for label, ep_dir in tqdm.tqdm(episodes):
        data, n = load_episode(ep_dir, patches, args.tactile_mode)
        extra = {"observation.language.tokens", "observation.language.attention_mask", "task_category"}
        assert set(data) | extra == set(features)
        assert all(len(v) == n for v in data.values()), ep_dir
        goal = args.goal or label
        tokens, attn = tokenize(goal)
        category = np.array([categories.index(label)], np.int64)
        for i in range(n):
            frame = {k: v[i] for k, v in data.items()}
            frame.update({"observation.language.tokens": tokens, "observation.language.attention_mask": attn,
                          "task_category": category, "task": goal})
            dataset.add_frame(frame)
        dataset.save_episode()

    print("done:", dataset.meta.total_episodes, "episodes,", dataset.meta.total_frames, "frames")


if __name__ == "__main__":
    main()
