"""Compare the actions of a real-robot deploy log (eval_g1_hdr_tac.py --log-dir) with the training dataset actions.

Answers "is the policy doing what the demonstrations did?":
  1. per-joint distribution: deploy raw_action mean/std/range vs dataset action, share of deploy steps outside the
     dataset [p1, p99] and [min, max]
  2. smoothness: per-step |Δaction| of deploy vs dataset (the dataset has no chunk boundaries, so jumps much larger
     than the dataset p99 come from re-planning)
  3. novelty over time: distance of every deploy action (arm, 14-d) to its nearest dataset action, against the
     same distance for dataset frames to other episodes (leave-episode-out baseline)
  4. |action - state|: how far ahead of the state the action is, deploy vs dataset (large hand gaps with the hand
     closing = fingers blocked by an object, as when grasping in the demos)
  5. duration: deploy length vs dataset episode lengths

Joint order (as converted by convert_hdr_tac_to_lerobot.py): left arm 7, right arm 7, left hand 6, right hand 6.
(The `names` in the dataset's info.json list left arm, left hand, right arm, right hand: that label list is wrong.)

Usage:
  python unitree_lerobot/eval_robot/compare_deploy_to_dataset.py outputs/deploy_logs/deploy_20261209_102112.npz \
      --repo-id eunjuri/hdr_tac_dataset_image
  python unitree_lerobot/eval_robot/compare_deploy_to_dataset.py outputs/deploy_logs/*.npz --repo-id ... --category 1
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_deploy_log import ARM, GROUPS, NAMES, load  # noqa: E402


def dataset_files(repo_id, root):
    if root:
        fs = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
        if fs:
            return fs
    from huggingface_hub import snapshot_download

    try:
        d = snapshot_download(repo_id, repo_type="dataset", allow_patterns=["data/*/*.parquet"], local_files_only=True)
    except Exception:
        d = snapshot_download(repo_id, repo_type="dataset", allow_patterns=["data/*/*.parquet"])
    return sorted(glob.glob(os.path.join(d, "data", "*", "*.parquet")))


def load_dataset(repo_id, root, category=None):
    import pandas as pd

    acts, states, eps = [], [], []
    for f in dataset_files(repo_id, root):
        cols = ["action", "observation.state", "episode_index"]
        df = pd.read_parquet(f, columns=cols + (["task_category"] if category is not None else []))
        if category is not None:
            df = df[df["task_category"] == category]
            if df.empty:
                continue
        acts.append(np.stack(df["action"].to_numpy())[:, :26])
        states.append(np.stack(df["observation.state"].to_numpy())[:, :26])
        eps.append(df["episode_index"].to_numpy())
    if not acts:
        raise SystemExit("no dataset frames found")
    return np.concatenate(acts).astype(np.float64), np.concatenate(states).astype(np.float64), np.concatenate(eps)


def diffs_within_episodes(x, eps):
    d = np.abs(np.diff(x, axis=0))
    return d[eps[1:] == eps[:-1]]


def nn_dist(query, ref, chunk=512):
    try:
        from scipy.spatial import cKDTree

        return cKDTree(ref).query(query)[0]
    except ImportError:
        out = np.empty(len(query))
        for i in range(0, len(query), chunk):
            q = query[i:i + chunk]
            out[i:i + chunk] = np.sqrt(((q[:, None] - ref[None]) ** 2).sum(-1).min(1))
        return out


def leave_episode_out_baseline(act, eps, n=3000, seed=0):
    """NN distance (arm) of sampled dataset frames to frames of *other* episodes."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(act), min(n, len(act)), replace=False)
    tree = cKDTree(act[:, ARM])
    out = np.empty(len(idx))
    for j, i in enumerate(idx):
        k = 64
        while True:
            d, nb = tree.query(act[i, ARM], k=min(k, len(act)))
            ok = eps[nb] != eps[i]
            if ok.any() or k >= len(act):
                out[j] = d[ok][0] if ok.any() else np.nan
                break
            k *= 4
    return out


def compare(log, ds_act, ds_state, ds_eps, baseline, n_action_steps, fps):
    a, s, t = log["raw_action"], log["state"], log["t"]
    r = {}
    p1, p99 = np.percentile(ds_act, 1, 0), np.percentile(ds_act, 99, 0)
    lo, hi = ds_act.min(0), ds_act.max(0)
    mu, sd = ds_act.mean(0), ds_act.std(0) + 1e-6
    r["joint"] = {
        "ds_mean": mu, "ds_std": sd, "ds_p1": p1, "ds_p99": p99, "ds_min": lo, "ds_max": hi,
        "dep_mean": a.mean(0), "dep_std": a.std(0), "dep_min": a.min(0), "dep_max": a.max(0),
        "mean_z": (a.mean(0) - mu) / sd,
        "out_p": ((a < p1) | (a > p99)).mean(0),
        "out_range": ((a < lo) | (a > hi)).mean(0),
    }
    ds_jump = diffs_within_episodes(ds_act, ds_eps)
    dep_jump = np.abs(np.diff(a, axis=0))
    r["jump"] = {g: {"ds_p50": np.percentile(ds_jump[:, sl].max(1), 50),
                     "ds_p99": np.percentile(ds_jump[:, sl].max(1), 99),
                     "dep_p50": np.percentile(dep_jump[:, sl].max(1), 50),
                     "dep_p99": np.percentile(dep_jump[:, sl].max(1), 99)} for g, sl in GROUPS.items()}
    ds_arm_p99 = r["jump"]["arm"]["ds_p99"]
    big = dep_jump[:, ARM].max(1) > ds_arm_p99
    r["jump_big_frac"] = float(big.mean())
    if n_action_steps and n_action_steps > 1:
        boundary = (np.arange(1, len(dep_jump) + 1) % n_action_steps) == 0
        r["jump_big_at_boundary"] = float(boundary[big].mean()) if big.any() else float("nan")

    nn = nn_dist(a[:, ARM], ds_act[:, ARM])
    r["nn"] = nn
    r["nn_baseline"] = baseline
    b95, b99 = np.nanpercentile(baseline, 95), np.nanpercentile(baseline, 99)
    r["nn_summary"] = {"dep_median": np.median(nn), "dep_p95": np.percentile(nn, 95),
                       "base_median": np.nanmedian(baseline), "base_p95": b95, "base_p99": b99,
                       "frac_above_base_p99": float((nn > b99).mean())}

    r["gap"] = {g: {"ds": float(np.abs(ds_act[:, sl] - ds_state[:, sl]).mean()),
                    "dep": float(np.abs(a[:, sl] - s[:, sl]).mean())} for g, sl in GROUPS.items()}

    ep_len = np.bincount(ds_eps)[np.unique(ds_eps)] / fps
    r["duration"] = {"deploy_s": float(t[-1] - t[0]), "ds_mean_s": ep_len.mean(), "ds_min_s": ep_len.min(),
                     "ds_max_s": ep_len.max()}
    return r


def print_report(name, r, top=8):
    j = r["joint"]
    print(f"\n=== {name} vs dataset ===")
    d = r["duration"]
    print(f"duration: deploy {d['deploy_s']:.1f}s | dataset episodes mean {d['ds_mean_s']:.1f}s "
          f"(min {d['ds_min_s']:.1f}, max {d['ds_max_s']:.1f})")

    print("\n[distribution] deploy raw_action vs dataset action")
    print(f"  {'joint':18s} {'ds mean±std':>14s} {'dep mean±std':>14s} {'z':>6s} {'ds [min,max]':>16s} "
          f"{'dep [min,max]':>16s} {'out p1-99':>9s} {'out range':>9s}")
    order = np.argsort(-(j["out_p"] + np.abs(j["mean_z"]) / 10))
    for i in order[:top]:
        print(f"  {NAMES[i]:18s} {j['ds_mean'][i]:6.2f}±{j['ds_std'][i]:5.2f}  {j['dep_mean'][i]:6.2f}±"
              f"{j['dep_std'][i]:5.2f} {j['mean_z'][i]:6.2f}  [{j['ds_min'][i]:6.2f},{j['ds_max'][i]:6.2f}]"
              f"  [{j['dep_min'][i]:6.2f},{j['dep_max'][i]:6.2f}] {100 * j['out_p'][i]:8.1f}% "
              f"{100 * j['out_range'][i]:8.1f}%")
    for g, sl in GROUPS.items():
        print(f"  {g:10s} joints with >5% of steps outside dataset p1-p99: "
              f"{int((j['out_p'][sl] > 0.05).sum())}/{sl.stop - sl.start}, mean |z| {np.abs(j['mean_z'][sl]).mean():.2f}")

    print("\n[smoothness] max-joint |Δaction| per step")
    for g, v in r["jump"].items():
        print(f"  {g:10s} dataset p50 {v['ds_p50']:.4f} p99 {v['ds_p99']:.4f} | deploy p50 {v['dep_p50']:.4f} "
              f"p99 {v['dep_p99']:.4f}  (p99 x{v['dep_p99'] / max(v['ds_p99'], 1e-9):.1f})")
    msg = f"  arm steps with a jump above dataset p99: {100 * r['jump_big_frac']:.1f}%"
    if "jump_big_at_boundary" in r:
        msg += f", of which at chunk boundaries: {100 * r['jump_big_at_boundary']:.0f}%"
    print(msg)

    n = r["nn_summary"]
    print("\n[novelty] arm action distance to the nearest dataset action (rad, L2 over 14 joints)")
    print(f"  deploy median {n['dep_median']:.3f} p95 {n['dep_p95']:.3f} | dataset leave-episode-out baseline "
          f"median {n['base_median']:.3f} p95 {n['base_p95']:.3f} p99 {n['base_p99']:.3f}")
    print(f"  deploy steps beyond baseline p99: {100 * n['frac_above_base_p99']:.1f}%")

    print("\n[action - state] mean |action - state|")
    for g, v in r["gap"].items():
        print(f"  {g:10s} dataset {v['ds']:.3f} | deploy {v['dep']:.3f}  (x{v['dep'] / max(v['ds'], 1e-9):.1f})")


def plot(name, log, r, ds_act, ds_state, ds_eps, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, t = log["raw_action"], log["t"]
    stem = Path(name).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    # per-joint histograms
    fig, axes = plt.subplots(4, 7, figsize=(22, 11))
    axes = axes.ravel()
    for i in range(26):
        ax = axes[i]
        lo = min(ds_act[:, i].min(), a[:, i].min())
        hi = max(ds_act[:, i].max(), a[:, i].max())
        bins = np.linspace(lo, hi + 1e-6, 50)
        ax.hist(ds_act[:, i], bins, density=True, color="#9aa5b1", alpha=0.8, label="dataset")
        ax.hist(a[:, i], bins, density=True, histtype="step", color="#e07b39", lw=1.5, label="deploy")
        ax.set_title(f"{NAMES[i]}  z={r['joint']['mean_z'][i]:.1f}", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for ax in axes[26:]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{stem}: action distribution, dataset (grey) vs deploy raw_action (orange)")
    fig.tight_layout()
    f = out_dir / f"{stem}_vs_dataset_hist.png"
    fig.savefig(f, dpi=100)
    plt.close(fig)
    files.append(f)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    # novelty over time
    ax = axes[0, 0]
    b = r["nn_baseline"]
    ax.plot(t, r["nn"], lw=0.7, color="#e07b39", label="deploy")
    for q, ls in ((50, ":"), (95, "--"), (99, "-")):
        ax.axhline(np.nanpercentile(b, q), color="k", ls=ls, lw=0.8, label=f"dataset baseline p{q}")
    ax.set_title("arm: distance to nearest dataset action")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # jump distributions
    ax = axes[0, 1]
    dj = diffs_within_episodes(ds_act, ds_eps)[:, ARM].max(1)
    pj = np.abs(np.diff(a, axis=0))[:, ARM].max(1)
    bins = np.logspace(-4, 0, 60)
    ax.hist(dj, bins, density=True, color="#9aa5b1", alpha=0.8, label="dataset")
    ax.hist(pj, bins, density=True, histtype="step", color="#e07b39", lw=1.5, label="deploy")
    ax.set_xscale("log")
    ax.set_title("arm: max-joint |Δaction| per step (rad)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # mean z per joint
    ax = axes[1, 0]
    x = np.arange(26)
    z = r["joint"]["mean_z"]
    ax.bar(x, z, color=np.where(np.abs(z) > 1, "#d1495b", "#3a78c2"))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [n.replace("Shoulder", "Sh").replace("Wrist", "Wr") for n in NAMES], rotation=90, fontsize=7)
    ax.set_title("deploy mean - dataset mean, in dataset std (|z|>1 red)")
    ax.grid(alpha=0.3, axis="y")

    # out of range share per joint
    ax = axes[1, 1]
    ax.bar(x - 0.2, 100 * r["joint"]["out_p"], 0.4, color="#e07b39", label="outside dataset p1-p99")
    ax.bar(x + 0.2, 100 * r["joint"]["out_range"], 0.4, color="#d1495b", label="outside dataset min-max")
    ax.set_xticks(x, [n.replace("Shoulder", "Sh").replace("Wrist", "Wr") for n in NAMES], rotation=90, fontsize=7)
    ax.set_ylabel("% of deploy steps")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"{stem} vs dataset")
    fig.tight_layout()
    f = out_dir / f"{stem}_vs_dataset.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="deploy_*.npz file(s)")
    ap.add_argument("--repo-id", default="eunjuri/hdr_tac_dataset_image")
    ap.add_argument("--root", default=None, help="local dataset copy (default: HF cache)")
    ap.add_argument("--category", type=int, default=None, help="only dataset episodes with this task_category")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out-dir", default=None, help="plots (default: <log dir>/analysis)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    ds_act, ds_state, ds_eps = load_dataset(args.repo_id, args.root, args.category)
    print(f"dataset {args.repo_id}: {len(ds_act)} frames, {len(np.unique(ds_eps))} episodes"
          + (f" (task_category {args.category})" if args.category is not None else ""))
    baseline = leave_episode_out_baseline(ds_act, ds_eps)

    rows = []
    for p in args.logs:
        log = load(p)
        r = compare(log, ds_act, ds_state, ds_eps, baseline, args.n_action_steps, args.fps)
        print_report(Path(p).name, r)
        if not args.no_plots:
            out = Path(args.out_dir) if args.out_dir else Path(p).parent / "analysis"
            for f in plot(Path(p).name, log, r, ds_act, ds_state, ds_eps, out):
                print(f"plot -> {f}")
        rows.append((Path(p).name, r))

    if len(rows) > 1:
        print("\n=== summary ===")
        print(f"{'file':32s} {'arm|z|':>7s} {'NNmed':>6s} {'>p99%':>6s} {'jumpX':>6s} {'bigJ%':>6s}")
        for name, r in rows:
            print(f"{name:32s} {np.abs(r['joint']['mean_z'][ARM]).mean():7.2f} {r['nn_summary']['dep_median']:6.3f} "
                  f"{100 * r['nn_summary']['frac_above_base_p99']:6.1f} "
                  f"{r['jump']['arm']['dep_p99'] / max(r['jump']['arm']['ds_p99'], 1e-9):6.1f} "
                  f"{100 * r['jump_big_frac']:6.1f}")


if __name__ == "__main__":
    main()
