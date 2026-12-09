"""Offline diagnosis of "the policy shakes less than the demonstrations" for HDR_TAC ACT policies.

For every frame of the chosen dataset episodes the full predicted chunk (chunk_size x 26) is stored, so all
execution schemes can be compared on the same predictions:
  n1   = chunk[t][0]                     (re-plan every frame)
  n10  = chunk[10*floor(t/10)][t % 10]   (as deployed, --n-action-steps 10)
  n100 = chunk[100*floor(t/100)][t % 100]
Shake = right-arm action band-passed to --band Hz (the demos shake the right arm at ~2-3 Hz).

Reports
  1. shake RMS of the recorded action vs n1 / n10 / n100 rollouts (open-loop on recorded observations)
  2. shake amplitude and phase agreement inside a chunk as a function of the horizon k (0..chunk_size):
     if the amplitude decays with k, the model averages over shake phases (ACT with z = 0)
  3. input ablation: the same with the state input low-passed (state without the shake, as on the robot when the
     arm does not follow the commanded shake) and with the camera images frozen: which input carries the shake
     phase
Saves npz with all chunks + plots to --out-dir.

Usage (repo root):
  PYTHONPATH=unitree_lerobot/lerobot:. python unitree_lerobot/eval_robot/diagnose_shake_offline.py \
      --policy-path eunjuri/act_notactile_v2_hdr_tac --repo-id eunjuri/hdr_tac_dataset_image \
      --episodes 2 6 9 12 --out-dir outputs/shake_diag/act_notactile
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt

import lerobot.common.datasets.lerobot_dataset as ld
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_g1_hdr_tac import load_policy, resolve_policy_path  # noqa: E402


class _TorchCompat:
    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def stack(tensors, *args, **kwargs):
        return torch.stack(list(tensors), *args, **kwargs)


ld.torch = _TorchCompat()

R_ARM = slice(7, 14)
R_NAMES = ["R_ShoulderPitch", "R_ShoulderRoll", "R_ShoulderYaw", "R_Elbow", "R_WristRoll", "R_WristPitch",
           "R_WristYaw"]
FPS = 30


def bandpass(x, band, axis=0):
    b, a = butter(2, [band[0] / (FPS / 2), band[1] / (FPS / 2)], btype="band")
    return filtfilt(b, a, x, axis=axis, padlen=min(x.shape[axis] - 1, 3 * max(len(a), len(b))))


def lowpass(x, fc):
    b, a = butter(2, fc / (FPS / 2))
    return filtfilt(b, a, x, axis=0)


def rms(x):
    return float(np.sqrt((x ** 2).sum(-1).mean()))


@torch.no_grad()
def predict_chunk(policy, batch):
    """Full unnormalized chunk (chunk_size, 26), the same computation select_action does before queueing."""
    b = policy.normalize_inputs(batch)
    if policy.config.image_features:
        b = dict(b)
        b["observation.images"] = [b[k] for k in policy.config.image_features]
    actions = policy.model(b)[0]
    return policy.unnormalize_outputs({"action": actions})["action"][0].float().cpu().numpy()


def rollout(chunks, n):
    T = len(chunks)
    return np.stack([chunks[(t // n) * n][t % n] for t in range(T)])


def run_episode(policy, dataset, pos, in_keys, device, variant, state_lp_hz):
    start, end = int(dataset.episode_data_index["from"][pos]), int(dataset.episode_data_index["to"][pos])
    items = [dataset[i] for i in range(start, end)]
    gt = np.stack([it["action"].numpy() for it in items])[:, :26]
    states = np.stack([it["observation.state"].numpy() for it in items])
    feed_state = states.copy()
    if variant == "state_lowpass":
        feed_state[:, :14] = lowpass(states[:, :14], state_lp_hz)
    chunks = []
    frozen = None
    for t, it in enumerate(items):
        batch = {k: it[k].unsqueeze(0).to(device) for k in in_keys}
        batch["observation.state"] = torch.as_tensor(feed_state[t], dtype=torch.float32).unsqueeze(0).to(device)
        if variant == "images_frozen":
            if frozen is None or t % 30 == 0:  # image refreshed only once per second
                frozen = {k: batch[k] for k in in_keys if "images" in k}
            batch.update(frozen)
        chunks.append(predict_chunk(policy, batch))
    return gt, states[:, :26], np.stack(chunks)


def shake_mask(gt, band, frac=0.4):
    """Frames where the recorded right-arm shake envelope exceeds frac x its episode max."""
    bp = bandpass(gt[:, R_ARM], band)
    env = np.sqrt(np.convolve((bp ** 2).sum(1), np.ones(15) / 15, mode="same"))
    return env > frac * env.max(), env


def horizon_profile(gt, chunks, mask, band, bins):
    """Shake RMS of chunk[t, k-bin] vs recorded gt[t+k-bin] and their correlation, for shake frames t."""
    H = chunks.shape[1]
    T = len(gt)
    amp_pred, amp_gt, corr = [], [], []
    ts = [t for t in np.where(mask)[0] if t + H <= T]
    if not ts:
        return None
    P = np.stack([bandpass(chunks[t][:, R_ARM], band) for t in ts])  # (n, H, 7)
    G = np.stack([bandpass(gt[t:t + H, R_ARM], band) for t in ts])
    for k0, k1 in bins:
        p, g = P[:, k0:k1], G[:, k0:k1]
        amp_pred.append(rms(p))
        amp_gt.append(rms(g))
        corr.append(float((p * g).sum() / np.sqrt((p ** 2).sum() * (g ** 2).sum() + 1e-12)))
    return np.array(amp_pred), np.array(amp_gt), np.array(corr), len(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-path", required=True)
    ap.add_argument("--repo-id", default="eunjuri/hdr_tac_dataset_image")
    ap.add_argument("--root", default=None)
    ap.add_argument("--exclude", nargs="*", default=None, help="default: dataset inputs the checkpoint lacks")
    ap.add_argument("--episodes", type=int, nargs="+", default=[2, 6, 9, 12, 17, 18],
                    help="default: some validation-split episodes")
    ap.add_argument("--band", type=float, nargs=2, default=[1.5, 5.0])
    ap.add_argument("--variants", nargs="+", default=["normal", "state_lowpass", "images_frozen"])
    ap.add_argument("--state-lowpass-hz", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    path = resolve_policy_path(args.policy_path)
    exclude = args.exclude
    if exclude is None:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

        trained = set(json.load(open(os.path.join(path, "config.json")))["input_features"])
        feats = LeRobotDatasetMetadata(args.repo_id, root=args.root).features
        exclude = [k for k in feats if k.startswith("observation.") and k not in trained]
    policy, _ = load_policy(path, args.repo_id, args.root, exclude, None, None, args.device)
    in_keys = list(policy.config.input_features)
    H = policy.config.chunk_size
    bins = [(k, min(k + 10, H)) for k in range(0, H, 10)]
    print(f"policy {path}\n  inputs {in_keys}\n  chunk_size {H}  use_vae {policy.config.use_vae}")

    dataset = LeRobotDataset(args.repo_id, root=args.root, episodes=args.episodes, video_backend="pyav")
    band = tuple(args.band)
    results = {v: {"gt": [], "n1": [], "n10": [], "n100": [], "prof": []} for v in args.variants}
    saved = {}
    for pos, ep in enumerate(args.episodes):
        for v in args.variants:
            gt, st, chunks = run_episode(policy, dataset, pos, in_keys, args.device, v, args.state_lowpass_hz)
            mask, _ = shake_mask(gt, band)
            r = results[v]
            r["gt"].append(rms(bandpass(gt[:, R_ARM], band)[mask]))
            for n in (1, 10, 100):
                r[f"n{n}"].append(rms(bandpass(rollout(chunks, n)[:, R_ARM], band)[mask]))
            prof = horizon_profile(gt, chunks, mask, band, bins)
            if prof is not None:
                r["prof"].append(prof)
            saved[f"ep{ep}_{v}_chunks"] = chunks.astype(np.float32)
            saved[f"ep{ep}_gt"], saved[f"ep{ep}_state"], saved[f"ep{ep}_mask"] = gt, st, mask
            print(f"ep {ep:3d} {v:14s} shake RMS (shake frames): recorded {r['gt'][-1]:.3f} | n1 {r['n1'][-1]:.3f}"
                  f" n10 {r['n10'][-1]:.3f} n100 {r['n100'][-1]:.3f}", flush=True)
    np.savez_compressed(out / "chunks.npz", **saved)

    summary = {}
    print(f"\n=== summary over episodes {args.episodes} (band {band[0]}-{band[1]} Hz, right arm) ===")
    for v, r in results.items():
        g = np.mean(r["gt"])
        s = {"recorded": g, **{f"n{n}": np.mean(r[f"n{n}"]) for n in (1, 10, 100)}}
        print(f"[{v}] shake RMS recorded {g:.3f} | " + " ".join(
            f"n{n} {s[f'n{n}']:.3f} ({100 * s[f'n{n}'] / g:.0f}%)" for n in (1, 10, 100)))
        if r["prof"]:
            w = np.array([p[3] for p in r["prof"]], float)
            ap_ = np.average([p[0] for p in r["prof"]], 0, w)
            ag_ = np.average([p[1] for p in r["prof"]], 0, w)
            cc_ = np.average([p[2] for p in r["prof"]], 0, w)
            print("  horizon k      " + " ".join(f"{k0:>5d}" for k0, _ in bins))
            print("  amp pred/rec   " + " ".join(f"{x:5.2f}" for x in ap_ / ag_))
            print("  corr w/ rec    " + " ".join(f"{x:5.2f}" for x in cc_))
            s.update(amp_ratio_by_horizon=(ap_ / ag_).tolist(), corr_by_horizon=cc_.tolist())
        summary[v] = {k: (float(x) if np.isscalar(x) else x) for k, x in s.items()}
    json.dump({"policy": str(path), "episodes": args.episodes, "band": band, "summary": summary},
              open(out / "summary.json", "w"), indent=2)
    plot(saved, args.episodes, args.variants, band, out)
    print(f"-> {out}")


def plot(saved, episodes, variants, band, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    j = 10  # R_Elbow
    for ep in episodes[:3]:
        gt, mask = saved[f"ep{ep}_gt"], saved[f"ep{ep}_mask"]
        idx = np.where(mask)[0]
        if not len(idx):
            continue
        t0 = max(0, idx[0] - 15)
        t1 = min(len(gt), t0 + 120)
        fig, axes = plt.subplots(len(variants) + 1, 1, figsize=(13, 2.6 * (len(variants) + 1)), sharex=True)
        for ax, v in zip(axes, variants):
            ch = saved[f"ep{ep}_{v}_chunks"]
            ax.plot(range(t0, t1), gt[t0:t1, j], "k", lw=1.5, label="recorded action")
            ax.plot(range(t0, t1), rollout(ch, 1)[t0:t1, j], color="#3a78c2", lw=1, label="n1")
            ax.plot(range(t0, t1), rollout(ch, 10)[t0:t1, j], color="#e07b39", lw=1, label="n10")
            ax.set_title(f"ep {ep} R_Elbow — {v}", fontsize=9)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        ax = axes[-1]
        ch = saved[f"ep{ep}_normal_chunks"]
        for t in range(t0, t1, 10):
            ax.plot(range(t, min(t + 40, len(gt))), ch[t][: min(40, len(gt) - t), j], lw=0.8)
        ax.plot(range(t0, t1), gt[t0:t1, j], "k", lw=1.5)
        ax.set_title("normal: first 40 steps of the chunk predicted every 10 frames (black = recorded)", fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_xlabel("frame")
        fig.tight_layout()
        fig.savefig(out / f"ep{ep}_r_elbow.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
