"""
Offline check of an HDR_TAC ACT policy (CILAB ACT, old lerobot API) on recorded episodes.

The policy is run exactly as on the robot (select_action, action chunks of n_action_steps executed
open-loop), but observations come from the dataset instead of the robot. Predicted actions are
compared with the recorded actions. By default the validation episodes of the training split
(train_test_split(val_ratio=0.3, seed=0) in cilab run.py) are used, i.e. episodes not trained on.

Reported per episode group:
  MAE of arm joints (rad), left/right Inspire hand (normalized 0-1), and the same for a "hold"
  baseline that always outputs the current state (a policy should beat it clearly).
A plot of predicted vs recorded actions for one episode is saved next to the summary.

Usage (repo root, lerobot conda env):
PYTHONPATH=unitree_lerobot/lerobot:. python unitree_lerobot/eval_robot/eval_hdr_tac_offline.py \
    --policy-path /path/to/checkpoints/100000/pretrained_model \
    --repo-id eunjuri/hdr_tac_dataset_image --root /media/eunju/KIAT/eunju/lerobot_datasets/hdr_tac_dataset_image \
    --exclude observation.language --out-dir outputs/offline_eval/act_tactile_image
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import lerobot.common.datasets.lerobot_dataset as ld
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.policies.act.configuration_act import ACTConfig
from lerobot.configs.policies import PreTrainedConfig
from cilab_unitree_lerobot.lerobot.lerobot.common.policies.factory import make_policy


class _TorchCompat:
    """datasets>=4 returns Column objects where this lerobot version expects lists (torch.stack)."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def stack(tensors, *args, **kwargs):
        return torch.stack(list(tensors), *args, **kwargs)


ld.torch = _TorchCompat()

GROUPS = {"arm": slice(0, 14), "left_hand": slice(14, 20), "right_hand": slice(20, 26)}


def val_episodes(lengths, val_ratio=0.3, seed=0):
    """Same split as cilab scripts/configs/preprocessing.py::train_test_split."""
    g = torch.Generator().manual_seed(seed)
    order = torch.tensor(list(range(len(lengths))))[torch.randperm(len(lengths), generator=g)].tolist()
    target, acc, val = sum(lengths) * val_ratio, 0, []
    for ep in order:
        if acc < target:
            val.append(ep)
            acc += lengths[ep]
    return sorted(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-path", required=True, help="pretrained_model dir (local) or HF repo id")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--exclude", nargs="*", default=["observation.language"],
                    help="same --exclude_input_features prefixes as in training")
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="default: validation split")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--plot-episode", type=int, default=None, help="episode to plot (default: first)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="override n_action_steps (e.g. 1 = re-plan every frame); default: as trained (open-loop chunk)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset(args.repo_id, root=args.root, video_backend="pyav")
    lengths = [int(dataset.episode_data_index["to"][i] - dataset.episode_data_index["from"][i])
               for i in range(dataset.num_episodes)]
    episodes = args.episodes if args.episodes else val_episodes(lengths)
    episodes = episodes[: args.max_episodes]

    try:
        cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    except Exception:  # config.json saved without a 'type' key (pod runs)
        cfg = ACTConfig.from_pretrained(args.policy_path)
    cfg.pretrained_path = args.policy_path
    if args.n_action_steps:
        cfg.n_action_steps = args.n_action_steps
    cfg.device = args.device
    policy = make_policy(cfg, ds_meta=dataset.meta, exclude_features=args.exclude)
    policy.eval()
    in_keys = list(policy.config.input_features)
    print("inputs:", {k: tuple(v.shape) for k, v in policy.config.input_features.items()})
    print("episodes:", episodes)

    per_ep, plot_data = {}, None
    plot_ep = args.plot_episode if args.plot_episode is not None else episodes[0]
    for ep in episodes:
        policy.reset()
        start, end = int(dataset.episode_data_index["from"][ep]), int(dataset.episode_data_index["to"][ep])
        preds, gts, states = [], [], []
        for idx in range(start, end):
            item = dataset[idx]
            batch = {k: item[k].unsqueeze(0).to(args.device) for k in in_keys}
            with torch.inference_mode():
                act = policy.select_action(batch).squeeze(0).float().cpu().numpy()
            preds.append(act)
            gts.append(item["action"].numpy())
            states.append(item["observation.state"][:26].numpy())
        preds, gts, states = map(np.stack, (preds, gts, states))
        res = {"frames": len(preds), "task_category": int(item["task_category"].reshape(-1)[0]) if "task_category" in item else None}
        for g, sl in GROUPS.items():
            res[f"mae_{g}"] = float(np.abs(preds[:, sl] - gts[:, sl]).mean())
            res[f"hold_mae_{g}"] = float(np.abs(states[:, sl] - gts[:, sl]).mean())
        per_ep[ep] = res
        print(ep, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
        if ep == plot_ep:
            plot_data = (preds, gts)

    summary = {k: float(np.mean([r[k] for r in per_ep.values()])) for k in per_ep[episodes[0]] if k.startswith(("mae", "hold"))}
    summary["episodes"] = episodes
    summary["policy_path"] = str(args.policy_path)
    json.dump({"summary": summary, "per_episode": per_ep}, open(out / "offline_eval.json", "w"), indent=2)
    print("SUMMARY", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items() if k != "episodes"}))

    preds, gts = plot_data
    names = policy.config.output_features["action"].shape[0]
    motor_names = dataset.meta.features["action"]["names"][0]
    show = [0, 3, 7, 10, 14, 17, 20, 23]  # a few arm joints + hand joints
    fig, axes = plt.subplots(len(show), 1, figsize=(10, 2 * len(show)), sharex=True)
    for ax, j in zip(axes, show):
        ax.plot(gts[:, j], label="recorded", lw=1.2)
        ax.plot(preds[:, j], label="policy", lw=1.0)
        ax.set_ylabel(motor_names[j], fontsize=7)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("frame (30 Hz)")
    fig.suptitle(f"episode {plot_ep}: policy vs recorded action")
    fig.tight_layout()
    fig.savefig(out / f"episode_{plot_ep}_actions.png", dpi=90)


if __name__ == "__main__":
    main()
