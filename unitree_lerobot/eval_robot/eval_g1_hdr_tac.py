"""
Real-robot deployment of the HDR_TAC policies (CILAB ACT / act_state_hist / Diffusion, old lerobot API) on G1 (29 DoF)
+ Inspire hands.

Observations are built exactly like convert_hdr_tac_to_lerobot.py built the training data:
  observation.state                 26 = left arm 7, right arm 7, left hand 6, right hand 6 (hands 0-1, 1 = open)
                                    (+ 150 raw custom-tactile values for the tactile_state models)
  observation.images.cam_left_high  head camera  (color_0), RGB 480x640, float 0-1
  observation.images.cam_third      third camera (color_4), RGB 480x640, float 0-1   (only models trained with it)
  observation.tactiles.custom_tactile_1.<patch>   board 1 patch, raw/255 as gray RGB (3,h,w) (tactile_image models)
Which inputs are needed is read from the checkpoint's config.json, so the same script runs all 6 models.

Modes
  --replay-raw EP_DIR   no robot, no sensors: feeds a recorded HDR_TAC episode (data.json, jpgs, npy) through the
                        same preprocessing and reports MAE vs. the recorded actions. Use it to check the setup.
  --dry-run             reads the real robot state, cameras and tactile board and runs the policy, but sends NO
                        commands. Prints how far each predicted action is from the current state.
  (default)             real control. Asks for 's' before moving. Ctrl+C stops and holds the current pose.

Policy options
  ACT:       --act-z zero (default, z = 0 as in training eval) | prior (z ~ N(0, I) per predicted chunk) | fixed (one
             z ~ N(0, I) for the whole run). prior/fixed only make sense for models whose latent is alive (e.g. the
             kl_weight 0.1 run; with kl_weight 10 the KL collapsed and z does nothing). --z-scale scales the sample.
  Diffusion: --num-inference-steps (default 10) with --noise-scheduler DDIM (default): the training DDPM schedule with
             100 denoising steps is too slow for 30 Hz. n_action_steps defaults to the checkpoint's (8).
  Both act_state_hist and diffusion stack consecutive calls as their observation history: keep --frequency 30.

Safety: the robot first moves slowly (--init-seconds) to the start pose; every commanded arm target is clipped to the
joint range seen in the training data (+ --joint-margin) and to --max-arm-step rad per control step from the previous
command. Run the arm in debug mode (L2+R2 on the remote) with the robot hung, as for teleoperation.

Example (repo root; env with the old lerobot + unitree_sdk2py + inspire_sdkpy + pyzmq + pyserial + logging_mp):
PYTHONPATH=unitree_lerobot/lerobot:. python unitree_lerobot/eval_robot/eval_g1_hdr_tac.py \
    --policy-path eunjuri/act_tactile_image_v2_hdr_tac --repo-id eunjuri/hdr_tac_dataset_image \
    --third-cam opencv:4 --tactile-port /dev/serial/by-id/usb-Silicon_Labs_CP2104_USB_to_UART_Bridge_Controller_02E4C934-if00-port0 \
    --dry-run
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.policies.act.configuration_act import ACTConfig
from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.configs.policies import PreTrainedConfig
from cilab_unitree_lerobot.lerobot.lerobot.common.policies.act.configuration_act_state_hist import ACTStateHistConfig
from cilab_unitree_lerobot.lerobot.lerobot.common.policies.factory import make_policy
from unitree_lerobot.utils.constants import CUSTOM_TACTILE_PATCHES

IMG_H, IMG_W = 480, 640
TACTILE_PREFIX = "observation.tactiles.custom_tactile_1."
BOARD1_PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2104_USB_to_UART_Bridge_Controller_02E4C934-if00-port0"
ARM, LH, RH = slice(0, 14), slice(14, 20), slice(20, 26)
STALE_S = 0.5  # a sensor frame older than this stops the run


# ----------------------------------------------------------------------------------------------- sensors
class ZmqStream:
    """Latest frame of a unitree image_server stream (one JPEG per message, head|wrist cams concatenated)."""

    def __init__(self, host, port):
        import zmq

        self.frame, self.stamp = None, 0.0
        self._sock = zmq.Context.instance().socket(zmq.SUB)
        self._sock.setsockopt(zmq.CONFLATE, 1)  # keep only the newest message
        self._sock.connect(f"tcp://{host}:{port}")
        self._sock.setsockopt_string(zmq.SUBSCRIBE, "")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            img = cv2.imdecode(np.frombuffer(self._sock.recv(), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self.frame, self.stamp = img, time.monotonic()


class OpenCVStream:
    """Camera attached to this PC (e.g. the third-person camera)."""

    def __init__(self, device):
        self.frame, self.stamp = None, 0.0
        dev = int(device) if str(device).isdigit() else device
        self._cap = cv2.VideoCapture(dev)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMG_W)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_H)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {device}")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, img = self._cap.read()
            if ok:
                self.frame, self.stamp = img, time.monotonic()
            else:
                time.sleep(0.005)


class Crop:
    """Column range [x0, x1) of another stream (e.g. the head part of the concatenated image_server frame)."""

    def __init__(self, src, x0, x1):
        self.src, self.x0, self.x1 = src, x0, x1

    @property
    def stamp(self):
        return self.src.stamp

    @property
    def frame(self):
        f = self.src.frame
        if f is None:
            return None
        if f.shape[1] < self.x1:
            raise RuntimeError(f"stream is {f.shape[1]} px wide, crop {self.x0}:{self.x1} does not fit")
        return f[:, self.x0:self.x1]


class TactileBoard:
    """32x32 custom tactile board (tactilesensor_recent_code.ino): 'w' -> 1024 uint8 row-major + b'\\n'."""

    def __init__(self, port, baud=1_000_000):
        import serial

        self.frame, self.stamp = None, 0.0
        self._ser = serial.Serial(port, baud, timeout=0.05, write_timeout=1.0)
        time.sleep(2.0)  # board resets on open
        self._ser.reset_input_buffer()
        self._drain()
        threading.Thread(target=self._loop, daemon=True).start()

    def _drain(self, idle=1.2, limit=15.0):
        t0 = last = time.monotonic()
        while time.monotonic() - last < idle:
            if self._ser.read(4096):
                last = time.monotonic()
            if time.monotonic() - t0 > limit:
                raise RuntimeError("tactile serial never went idle; close other programs using the port")

    def _read(self, n, timeout=3.0):
        buf, end = bytearray(), time.monotonic() + timeout
        while len(buf) < n:
            if time.monotonic() > end:
                raise TimeoutError(f"tactile: got {len(buf)}/{n} bytes")
            buf.extend(self._ser.read(n - len(buf)))
        return bytes(buf)

    def _loop(self):
        while True:
            self._ser.write(b"w")
            self._ser.flush()
            payload = self._read(1024)
            if self._read(1, 0.5) != b"\n":
                self._ser.reset_input_buffer()
                self._drain()
                continue
            self.frame = np.frombuffer(payload, np.uint8).reshape(32, 32).astype(np.float32)
            self.stamp = time.monotonic()


def fresh(stream, name):
    if stream.frame is None or time.monotonic() - stream.stamp > STALE_S:
        raise RuntimeError(f"{name}: no frame for {STALE_S}s")
    return stream.frame


def wait_for(stream, name, timeout=10.0):
    end = time.monotonic() + timeout
    while stream.frame is None:
        if time.monotonic() > end:
            raise RuntimeError(f"{name}: nothing received in {timeout}s")
        time.sleep(0.05)
    print(f"[ok] {name}: {stream.frame.shape}")


# ----------------------------------------------------------------------------------------------- observation
def img_tensor(bgr):
    if bgr.shape[:2] != (IMG_H, IMG_W):
        bgr = cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def build_obs(in_feats, state26, head_bgr, third_bgr, board):
    """Same layout as the training data (see convert_hdr_tac_to_lerobot.load_episode)."""
    obs = {}
    state = torch.as_tensor(state26, dtype=torch.float32)
    n_state = in_feats["observation.state"].shape[0]
    if n_state > 26:  # tactile_state models: raw patch values appended, row-major, patch order of the constants
        tac = np.concatenate([board[r0:r1, c0:c1].reshape(-1) for r0, r1, c0, c1 in CUSTOM_TACTILE_PATCHES.values()])
        state = torch.cat([state, torch.from_numpy(tac.astype(np.float32))])
        assert state.shape[0] == n_state, (state.shape, n_state)
    obs["observation.state"] = state
    if "observation.images.cam_left_high" in in_feats:
        obs["observation.images.cam_left_high"] = img_tensor(head_bgr)
    if "observation.images.cam_third" in in_feats:
        obs["observation.images.cam_third"] = img_tensor(third_bgr)
    for key in in_feats:
        if key.startswith(TACTILE_PREFIX):
            r0, r1, c0, c1 = CUSTOM_TACTILE_PATCHES[key[len(TACTILE_PREFIX):]]
            g = torch.from_numpy(np.clip(board[r0:r1, c0:c1], 0, 255) / 255.0).float()
            obs[key] = g.unsqueeze(0).repeat(3, 1, 1)
    missing = set(in_feats) - set(obs)
    if missing:
        raise KeyError(f"policy needs inputs this script does not build: {missing}")
    return obs


# ----------------------------------------------------------------------------------------------- robot
class PassiveRobot:
    """Reads arm / hand state over DDS without publishing anything (dry run)."""

    def __init__(self, nic):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from inspire_sdkpy import inspire_dds
        from unitree_lerobot.eval_robot.robot_control.robot_arm import G1_29_JointArmIndex, kTopicLowState
        from unitree_lerobot.eval_robot.robot_control.robot_hand_inspire import (
            kTopicInspireStateLeft, kTopicInspireStateRight)

        ChannelFactoryInitialize(0, nic) if nic else ChannelFactoryInitialize(0)
        self._idx = [j.value for j in G1_29_JointArmIndex]
        self._subs = [ChannelSubscriber(kTopicLowState, LowState_),
                      ChannelSubscriber(kTopicInspireStateLeft, inspire_dds.inspire_hand_state),
                      ChannelSubscriber(kTopicInspireStateRight, inspire_dds.inspire_hand_state)]
        for s in self._subs:
            s.Init()
        self._q = np.full(26, np.nan)
        threading.Thread(target=self._loop, daemon=True).start()
        while np.isnan(self._q).any():
            print("waiting for arm + hand state ...")
            time.sleep(0.5)

    def _loop(self):
        while True:
            arm, left, right = (s.Read() for s in self._subs)
            if arm is not None:
                self._q[ARM] = [arm.motor_state[i].q for i in self._idx]
            if left is not None:
                self._q[LH] = np.array(left.angle_act) / 1000.0
            if right is not None:
                self._q[RH] = np.array(right.angle_act) / 1000.0
            time.sleep(0.002)

    def state(self):
        return self._q.copy()


class Robot:
    """Arm (debug-mode lowcmd) + Inspire hands, using the repo's controllers. Hands are created on start()."""

    def __init__(self, nic):
        from unitree_lerobot.eval_robot.robot_control.robot_arm import G1_29_ArmController

        self._nic = nic
        self.arm = G1_29_ArmController(motion_mode=False)  # holds the current arm pose
        self.hand_state = None

    def start(self, init_hands):
        from multiprocessing import Array, Lock
        from unitree_lerobot.eval_robot.robot_control.robot_hand_inspire import Inspire_Controller

        self.left = Array("d", list(init_hands[:6]), lock=True)
        self.right = Array("d", list(init_hands[6:]), lock=True)
        self.hand_state, self._hand_action, self._lock = Array("d", 12, lock=False), Array("d", 12, lock=False), Lock()
        Inspire_Controller(self.left, self.right, self._lock, self.hand_state, self._hand_action,
                           network_interface=self._nic)

    def state(self):
        hands = np.array(self.hand_state[:]) if self.hand_state is not None else np.full(12, np.nan)
        return np.concatenate([self.arm.get_current_dual_arm_q(), hands])

    def command(self, a26):
        self.arm.ctrl_dual_arm(a26[ARM], np.zeros(14))
        if self.hand_state is not None:
            self.left[:] = list(np.clip(a26[LH], 0, 1))
            self.right[:] = list(np.clip(a26[RH], 0, 1))

    def move_to(self, target26, seconds, hz=50):
        start = self.state()
        # hands start from the last hand command (the state array may still be zeros right after start())
        start[14:] = np.concatenate([self.left[:], self.right[:]]) if self.hand_state is not None else target26[14:]
        for a in np.linspace(0, 1, max(2, int(seconds * hz))):
            self.command((1 - a) * start + a * target26)
            time.sleep(1 / hz)


# ----------------------------------------------------------------------------------------------- helpers
def load_policy(path, repo_id, root, exclude, n_action_steps, te_coeff, device,
                noise_scheduler="DDIM", num_inference_steps=10):
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    try:
        cfg = PreTrainedConfig.from_pretrained(path)
    except Exception:  # pod-saved config.json has no 'type'
        with open(os.path.join(path, "config.json")) as f:
            keys = json.load(f)
        if "noise_scheduler_type" in keys:
            cls = DiffusionConfig
        else:
            cls = ACTStateHistConfig if "n_state_history" in keys else ACTConfig
        cfg = cls.from_pretrained(path)
    is_diffusion = isinstance(cfg, DiffusionConfig)
    if getattr(cfg, "n_state_history", 0):
        print(f"  state history: {cfg.n_state_history} past frames; needs --frequency = dataset fps")
    cfg.pretrained_path, cfg.device = path, device
    if is_diffusion:
        if te_coeff is not None:
            raise SystemExit("--temporal-ensemble-coeff is ACT only")
        if n_action_steps:
            limit = cfg.horizon - cfg.n_obs_steps + 1
            if n_action_steps > limit:
                raise SystemExit(f"diffusion: --n-action-steps must be <= horizon - n_obs_steps + 1 = {limit}")
            cfg.n_action_steps = n_action_steps
        # same betas as training; DDIM can skip steps, DDPM needs all num_train_timesteps for good samples
        cfg.noise_scheduler_type, cfg.num_inference_steps = noise_scheduler, num_inference_steps
        print(f"  diffusion: n_obs_steps={cfg.n_obs_steps} horizon={cfg.horizon} "
              f"scheduler={noise_scheduler} x{num_inference_steps} (trained: DDPM x{cfg.num_train_timesteps})")
    elif te_coeff is not None:
        cfg.temporal_ensemble_coeff, cfg.n_action_steps = te_coeff, 1
    else:
        cfg.n_action_steps = n_action_steps or 10
    policy = make_policy(cfg, ds_meta=meta, exclude_features=exclude)
    policy.eval()
    return policy, meta


def set_act_latent(policy, mode, scale=1.0, seed=None):
    """ACT inference uses z = 0. 'prior' replaces it with z ~ N(0, scale^2 I), a new sample for every predicted chunk;
    'fixed' draws one z for the whole run. Done with a forward-pre-hook on encoder_latent_input_proj (the only consumer
    of z), so the model code is untouched. Returns the hook handle (None for 'zero')."""
    if mode == "zero":
        return None
    model = getattr(policy, "model", None)
    if model is None or not hasattr(model, "encoder_latent_input_proj"):
        raise SystemExit("--act-z is for ACT policies only")
    if not policy.config.use_vae:
        raise SystemExit("--act-z: this ACT was trained without the VAE (use_vae=False), there is no z")
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()
    dim = policy.config.latent_dim
    fixed = torch.randn(1, dim, generator=gen) * scale

    def hook(module, args):
        (z,) = args
        if mode == "fixed":
            new = fixed.expand(z.shape[0], -1)
        else:
            new = torch.randn(z.shape[0], dim, generator=gen) * scale
        return (new.to(device=z.device, dtype=z.dtype),)

    print(f"  ACT latent: z ~ N(0, {scale}^2 I), {'one sample for the run' if mode == 'fixed' else 'new sample per chunk'}"
          f"{'' if seed is None else f', seed {seed}'}")
    return model.encoder_latent_input_proj.register_forward_pre_hook(hook)


def resolve_policy_path(p, step="last"):
    """Local pretrained_model dir, or HF repo of a training run -> checkpoints/<step>/pretrained_model
    ('last' = the highest step in the repo; runs differ: ACT 100000, diffusion 60000)."""
    if os.path.isdir(p):
        return p
    from huggingface_hub import HfApi, snapshot_download

    if step == "last":
        steps = {f.split("/")[1] for f in HfApi().list_repo_files(p)
                 if f.startswith("checkpoints/") and f.endswith("/pretrained_model/config.json")}
        if not steps:
            raise SystemExit(f"no checkpoints/<step>/pretrained_model in {p}")
        step = max(steps, key=int)
    sub = f"checkpoints/{int(step):06d}/pretrained_model"
    local = snapshot_download(p, allow_patterns=[f"{sub}/*"])
    return os.path.join(local, sub)


def init_pose(meta, repo_id, root, how):
    """'mean' = per-joint median of the first frames of all training episodes, 'episode:N' = first frame of episode N."""
    import pandas as pd

    eps = range(meta.total_episodes) if how == "mean" else [int(how.split(":")[1])]
    rows = []
    for ep in eps:
        rel = meta.get_data_file_path(ep)
        f = Path(root) / rel if root else None
        if f is None or not f.exists():
            from huggingface_hub import hf_hub_download
            f = hf_hub_download(repo_id, str(rel), repo_type="dataset")
        rows.append(np.asarray(pd.read_parquet(f, columns=["observation.state"])["observation.state"].iloc[0])[:26])
    return np.median(rows, 0)


def action_limits(meta, margin):
    lo = np.asarray(meta.stats["action"]["min"], np.float64).reshape(-1)[:26] - margin
    hi = np.asarray(meta.stats["action"]["max"], np.float64).reshape(-1)[:26] + margin
    lo[14:], hi[14:] = np.maximum(lo[14:], 0), np.minimum(hi[14:], 1)
    return lo, hi


def safe_target(a, prev, lo, hi, max_step):
    a = np.clip(a, lo, hi)
    a[ARM] = prev[ARM] + np.clip(a[ARM] - prev[ARM], -max_step, max_step)
    return a


@torch.inference_mode()
def predict(policy, obs, device):
    batch = {k: v.unsqueeze(0).to(device) for k, v in obs.items()}
    return policy.select_action(batch).squeeze(0).float().cpu().numpy().astype(np.float64)


# ----------------------------------------------------------------------------------------------- modes
def replay_raw(policy, args):
    """Recorded episode -> same preprocessing -> policy; compares with the recorded actions."""
    ep = Path(args.replay_raw)
    frames = json.load(open(ep / "data.json"))["data"]
    parts = ["left_arm", "right_arm", "left_ee", "right_ee"]
    in_feats = policy.config.input_features
    preds, gts, states = [], [], []
    for fr in frames:
        s = np.concatenate([fr["states"][p]["qpos"] for p in parts])
        head = cv2.imread(str(ep / fr["colors"]["color_0"]))
        third = cv2.imread(str(ep / fr["colors"]["color_4"]))
        board = np.load(ep / fr["tactiles"]["custom_tactile_1"]).astype(np.float32)
        preds.append(predict(policy, build_obs(in_feats, s, head, third, board), args.device))
        gts.append(np.concatenate([fr["actions"][p]["qpos"] for p in parts]))
        states.append(s)
    preds, gts, states = map(np.array, (preds, gts, states))
    for name, sl in (("arm", ARM), ("left_hand", LH), ("right_hand", RH)):
        print(f"{name:10s} policy MAE {np.abs(preds[:, sl] - gts[:, sl]).mean():.4f}"
              f"   hold-baseline MAE {np.abs(states[:, sl] - gts[:, sl]).mean():.4f}")


def run_robot(policy, meta, args):
    in_feats = policy.config.input_features
    needs_third = "observation.images.cam_third" in in_feats
    needs_tactile = in_feats["observation.state"].shape[0] > 26 or any(k.startswith(TACTILE_PREFIX) for k in in_feats)
    print("policy inputs:", {k: tuple(v.shape) for k, v in in_feats.items()})

    # --- sensors
    main = ZmqStream(args.image_host, args.image_port)
    x0, x1 = map(int, args.head_crop.split(":"))
    head = Crop(main, x0, x1)
    wait_for(head, "head camera")
    third = None
    if needs_third:
        kind, _, spec = args.third_cam.partition(":")
        if kind == "opencv":
            third = OpenCVStream(spec)
        elif kind == "zmq":
            h, p = spec.rsplit(":", 1)
            third = ZmqStream(h, int(p))
        elif kind == "head-stream":
            a, b = map(int, spec.split(":"))
            third = Crop(main, a, b)
        else:
            raise SystemExit("this model uses cam_third: pass --third-cam opencv:<dev> | zmq:<host>:<port> | head-stream:<x0>:<x1>")
        wait_for(third, "third camera")
    elif args.third_cam != "none":
        print("[info] model was trained without cam_third; --third-cam ignored")
    board = None
    if needs_tactile:
        if args.tactile_port == "none":
            raise SystemExit("this model uses the custom tactile board: pass --tactile-port")
        board = TactileBoard(args.tactile_port)
        wait_for(board, "tactile board 1")
        print(f"     tactile now: min {board.frame.min():.0f} max {board.frame.max():.0f} (training data ~40-170, lower = pressed)")
    if args.snapshot:
        imgs = [head.frame] + ([cv2.resize(third.frame, (IMG_W, IMG_H))] if third else [])
        cv2.imwrite(args.snapshot, np.hstack([cv2.resize(i, (IMG_W, IMG_H)) for i in imgs]))
        print(f"[ok] camera snapshot -> {args.snapshot} (compare with color_0 / color_4 of a recorded episode)")

    # --- robot
    robot = PassiveRobot(args.network_interface) if args.dry_run else Robot(args.network_interface)
    lo, hi = action_limits(meta, args.joint_margin)
    start = robot.state() if args.init_pose == "current" else init_pose(meta, args.repo_id, args.root, args.init_pose)
    if args.init_pose == "current" and np.isnan(start[14:]).any():
        start[14:] = 1.0  # hands open
    cur = robot.state()
    np.set_printoptions(precision=3, suppress=True)
    print("current arm q :", cur[ARM])
    print("start pose arm:", start[ARM], f"(max diff {np.abs(cur[ARM] - start[ARM]).max():.2f} rad)")

    if not args.dry_run:
        if input(f"Enter 's' to move to the start pose in {args.init_seconds}s and run the policy: ").strip().lower() != "s":
            return
        robot.start(start[14:])
        robot.move_to(start, args.init_seconds)
        time.sleep(0.5)

    log = {"state": [], "raw_action": [], "command": [], "t": []}
    prev = start.copy()
    period = 1.0 / args.frequency
    policy.reset()
    step, t_start = 0, time.monotonic()
    print("running ... Ctrl+C to stop")
    try:
        while args.max_steps <= 0 or step < args.max_steps:
            t0 = time.monotonic()
            s = robot.state()
            if args.dry_run or np.isnan(s[14:]).any():
                s[14:] = np.where(np.isnan(s[14:]), prev[14:], s[14:])
            obs = build_obs(in_feats, s, fresh(head, "head camera"),
                            fresh(third, "third camera") if third else None,
                            fresh(board, "tactile board") if board else None)
            a = predict(policy, obs, args.device)
            cmd = safe_target(a, prev, lo, hi, args.max_arm_step)
            if not args.dry_run:
                robot.command(cmd)
            prev = cmd
            for k, v in (("state", s), ("raw_action", a), ("command", cmd), ("t", t0 - t_start)):
                log[k].append(v)
            step += 1
            if step % args.frequency == 0:
                d = np.abs(a - s)
                print(f"step {step:5d} | {step / (time.monotonic() - t_start):4.1f} Hz | |action-state| "
                      f"arm max {d[ARM].max():.3f} L {d[LH].max():.2f} R {d[RH].max():.2f}"
                      f"{' | clipped' if np.abs(cmd - a).max() > 1e-6 else ''}")
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        if not args.dry_run:
            robot.command(np.concatenate([robot.arm.get_current_dual_arm_q(), prev[14:]]))  # hold where it is
        if args.log_dir and log["t"]:
            Path(args.log_dir).mkdir(parents=True, exist_ok=True)
            f = Path(args.log_dir) / time.strftime("deploy_%Y%m%d_%H%M%S.npz")
            np.savez(f, **{k: np.array(v) for k, v in log.items()})
            print(f"log -> {f}")
    if not args.dry_run:
        ans = input("Enter 'h' to move the arms slowly to the home pose (zeros), anything else to keep holding and exit: ")
        if ans.strip().lower() == "h":
            robot.move_to(np.concatenate([np.zeros(14), np.ones(12)]), args.init_seconds)
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-path", required=True, help="pretrained_model dir, or HF repo of the run")
    ap.add_argument("--checkpoint-step", default="last", help="checkpoint of an HF run repo: last | <step, e.g. 60000>")
    ap.add_argument("--repo-id", required=True, help="eunjuri/hdr_tac_dataset_image (or _state for tactile_state)")
    ap.add_argument("--root", default=None, help="local copy of that dataset (optional; only meta + parquet used)")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="default: inferred from the checkpoint (inputs not in its config are dropped)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="actions executed per predicted chunk. ACT default 10 (trained chunk: 100; replay MAE (arm): "
                         "100 -> 0.119, 10 -> 0.082, 1 -> 0.075). Diffusion default: the checkpoint's (8)")
    ap.add_argument("--temporal-ensemble-coeff", type=float, default=None,
                    help="ACT temporal ensembling (e.g. 0.01); implies n_action_steps=1 (replay MAE was worse: 0.115)")
    ap.add_argument("--act-z", default="zero", choices=["zero", "prior", "fixed"],
                    help="ACT latent at inference: zero | prior (z~N(0,I) per chunk) | fixed (one sample per run)")
    ap.add_argument("--z-scale", type=float, default=1.0, help="std of the sampled z (--act-z prior/fixed)")
    ap.add_argument("--z-seed", type=int, default=None, help="seed of the sampled z (default: random)")
    ap.add_argument("--noise-scheduler", default="DDIM", choices=["DDIM", "DDPM"], help="diffusion sampler at inference")
    ap.add_argument("--num-inference-steps", type=int, default=10,
                    help="diffusion denoising steps (DDPM needs the trained 100)")
    ap.add_argument("--frequency", type=int, default=30, help="control rate, Hz (data was recorded at 30)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = until Ctrl+C)")
    ap.add_argument("--replay-raw", default=None, help="recorded HDR_TAC episode dir: offline check, no robot")
    ap.add_argument("--dry-run", action="store_true", help="real sensors + robot state, but send no commands")
    ap.add_argument("--image-host", default="192.168.123.164")
    ap.add_argument("--image-port", type=int, default=5555)
    ap.add_argument("--head-crop", default="0:640", help="x0:x1 columns of the image_server frame that are the head "
                                                         "camera as recorded in color_0 (left eye if binocular)")
    ap.add_argument("--third-cam", default="none",
                    help="opencv:<index or /dev/videoN> | zmq:<host>:<port> | head-stream:<x0>:<x1> | none")
    ap.add_argument("--tactile-port", default=BOARD1_PORT, help="serial port of custom tactile board 1, or none")
    ap.add_argument("--network-interface", default="", help="DDS network interface (e.g. enp3s0), default: auto")
    ap.add_argument("--init-pose", default="mean", help="mean | episode:<N> | current")
    ap.add_argument("--init-seconds", type=float, default=4.0, help="time for the slow moves to start / home pose")
    ap.add_argument("--max-arm-step", type=float, default=0.35,
                    help="max change of the arm target per control step, rad (data: 99th pct 0.03-0.29)")
    ap.add_argument("--joint-margin", type=float, default=0.1, help="rad beyond the training joint range allowed")
    ap.add_argument("--snapshot", default="deploy_cameras.jpg", help="save one camera frame at start ('' = off)")
    ap.add_argument("--log-dir", default="outputs/deploy_logs")
    args = ap.parse_args()

    path = resolve_policy_path(args.policy_path, args.checkpoint_step)
    exclude = args.exclude
    if exclude is None:  # drop every dataset input the checkpoint was not trained with
        trained = set(json.load(open(os.path.join(path, "config.json")))["input_features"])
        feats = LeRobotDatasetMetadata(args.repo_id, root=args.root).features
        exclude = [k for k in feats if k.startswith("observation.") and k not in trained]
    policy, meta = load_policy(path, args.repo_id, args.root, exclude, args.n_action_steps,
                               args.temporal_ensemble_coeff, args.device,
                               args.noise_scheduler, args.num_inference_steps)
    set_act_latent(policy, args.act_z, args.z_scale, args.z_seed)
    print(f"policy: {path}\n  type={policy.name} n_action_steps={policy.config.n_action_steps} "
          f"temporal_ensemble_coeff={getattr(policy.config, 'temporal_ensemble_coeff', None)}")
    if args.replay_raw:
        replay_raw(policy, args)
    else:
        run_robot(policy, meta, args)


if __name__ == "__main__":
    main()
