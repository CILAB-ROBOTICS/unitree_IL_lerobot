"""Analyze a real-robot deploy log written by eval_g1_hdr_tac.py (--log-dir, deploy_YYYYmmdd_HHMMSS.npz).

Log keys (one row per control step):
  state       (T, 26)  robot state read at the start of the step
  raw_action  (T, 26)  policy output (before safety clipping)
  command     (T, 26)  target actually sent (after joint-range + per-step arm clipping)
  t           (T,)     seconds since the policy loop started
26 = left arm 7, right arm 7, left hand 6, right hand 6 (hands 0-1, 1 = open).

Reports
  - timing: control rate, period jitter, overruns
  - safety clipping: how often / how much command differs from raw_action, per joint
  - tracking: command[t] vs state[t+lag] (best lag estimated), per joint
  - smoothness: step-to-step action jumps, and jumps at chunk boundaries (every --n-action-steps)
  - per-joint range of motion (did the robot actually move?)
and saves plots (time series per joint, timing, error/jump histograms) next to the log or to --out-dir.

Usage:
  python unitree_lerobot/eval_robot/analyze_deploy_log.py outputs/deploy_logs/deploy_20261209_102112.npz
  python unitree_lerobot/eval_robot/analyze_deploy_log.py outputs/deploy_logs/*.npz          # one summary row per log
  python unitree_lerobot/eval_robot/analyze_deploy_log.py LOG.npz --no-plots --n-action-steps 10
"""

import argparse
from pathlib import Path

import numpy as np

ARM, LH, RH = slice(0, 14), slice(14, 20), slice(20, 26)
_ARM_J = ["ShoulderPitch", "ShoulderRoll", "ShoulderYaw", "Elbow", "WristRoll", "WristPitch", "WristYaw"]
_HAND_J = ["Pinky", "Ring", "Middle", "Index", "ThumbBend", "ThumbRot"]
NAMES = ([f"L_{j}" for j in _ARM_J] + [f"R_{j}" for j in _ARM_J]
         + [f"LH_{j}" for j in _HAND_J] + [f"RH_{j}" for j in _HAND_J])
GROUPS = {"arm": ARM, "left_hand": LH, "right_hand": RH}


def load(path):
    d = np.load(path)
    log = {k: np.asarray(d[k], np.float64) for k in ("state", "raw_action", "command", "t")}
    n = len(log["t"])
    assert all(len(v) == n for v in log.values()), "inconsistent log lengths"
    return log


def best_lag(cmd, state, max_lag=15):
    """Lag (steps) minimizing mean |cmd[t] - state[t+lag]| over the arm joints."""
    errs = [np.abs(cmd[: len(cmd) - k, ARM] - state[k:, ARM]).mean() for k in range(1, max_lag + 1)]
    return int(np.argmin(errs)) + 1, errs


def analyze(path, freq, n_action_steps, clip_tol=1e-6):
    log = load(path)
    s, a, c, t = log["state"], log["raw_action"], log["command"], log["t"]
    T = len(t)
    r = {"file": Path(path).name, "steps": T, "duration_s": float(t[-1] - t[0]) if T > 1 else 0.0}

    # timing
    dt = np.diff(t)
    period = 1.0 / freq
    r["rate_hz"] = float(1.0 / dt.mean()) if len(dt) else float("nan")
    r["dt_ms"] = {"mean": dt.mean() * 1e3, "std": dt.std() * 1e3, "p99": np.percentile(dt, 99) * 1e3,
                  "max": dt.max() * 1e3} if len(dt) else {}
    r["overrun_frac"] = float((dt > 1.5 * period).mean()) if len(dt) else 0.0

    # NaNs (missing hand state etc.)
    r["nan_frac"] = {k: float(np.isnan(log[k]).any(1).mean()) for k in ("state", "raw_action", "command")}

    # safety clipping
    clip = np.abs(c - a)
    clipped = clip > clip_tol
    r["clip_step_frac"] = float(clipped.any(1).mean())
    r["clip_step_frac_arm"] = float(clipped[:, ARM].any(1).mean())
    r["clip_frac_per_joint"] = clipped.mean(0)
    r["clip_mag_per_joint"] = np.where(clipped.any(0), np.nanmax(np.where(clipped, clip, np.nan), 0, initial=0), 0)

    # tracking: command at step t should be reached by the state some steps later
    lag, lag_errs = best_lag(c, s) if T > 20 else (1, [])
    r["lag_steps"], r["lag_errs"] = lag, lag_errs
    err = c[: T - lag] - s[lag:]
    r["track_mae_per_joint"] = np.nanmean(np.abs(err), 0)
    r["track_max_per_joint"] = np.nanmax(np.abs(err), 0)
    # policy vs current state (what the console printed): how far the policy wants to go
    r["action_state_gap"] = {g: float(np.nanmean(np.abs(a[:, sl] - s[:, sl]))) for g, sl in GROUPS.items()}

    # smoothness
    da = np.abs(np.diff(a, axis=0))
    dc = np.abs(np.diff(c, axis=0))
    r["raw_jump_mean"] = {g: float(da[:, sl].mean()) for g, sl in GROUPS.items()}
    r["cmd_jump_p99"] = {g: float(np.percentile(dc[:, sl], 99)) for g, sl in GROUPS.items()}
    if n_action_steps and n_action_steps > 1 and len(da) > n_action_steps:
        # diff index i is the change from step i to i+1; a new chunk starts at steps k*n
        boundary = (np.arange(1, len(da) + 1) % n_action_steps) == 0
        arm_jump = da[:, ARM].max(1)
        r["chunk_jump_arm"] = {"boundary_mean": float(arm_jump[boundary].mean()),
                               "within_mean": float(arm_jump[~boundary].mean())}
        r["chunk_jump_arm"]["ratio"] = r["chunk_jump_arm"]["boundary_mean"] / max(r["chunk_jump_arm"]["within_mean"],
                                                                                   1e-9)
    # range of motion
    r["state_range"] = np.nanmax(s, 0) - np.nanmin(s, 0)
    r["cmd_range"] = np.nanmax(c, 0) - np.nanmin(c, 0)
    return log, r


def print_report(r, top=6):
    print(f"\n=== {r['file']} ===")
    print(f"steps {r['steps']}  duration {r['duration_s']:.1f}s  rate {r['rate_hz']:.2f} Hz")
    if r["dt_ms"]:
        d = r["dt_ms"]
        print(f"dt ms: mean {d['mean']:.1f}  std {d['std']:.1f}  p99 {d['p99']:.1f}  max {d['max']:.1f}  "
              f"overruns(>1.5 period) {100 * r['overrun_frac']:.1f}%")
    nan = {k: v for k, v in r["nan_frac"].items() if v > 0}
    if nan:
        print("NaN rows: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in nan.items()))

    print(f"\n[clipping] steps with any clipped joint: {100 * r['clip_step_frac']:.1f}%  "
          f"(arm only: {100 * r['clip_step_frac_arm']:.1f}%)")
    order = np.argsort(-r["clip_frac_per_joint"])[:top]
    for i in order:
        if r["clip_frac_per_joint"][i] > 0:
            print(f"  {NAMES[i]:18s} {100 * r['clip_frac_per_joint'][i]:5.1f}% of steps, max |raw-cmd| "
                  f"{r['clip_mag_per_joint'][i]:.3f}")

    print(f"\n[tracking] best lag command->state: {r['lag_steps']} steps")
    for g, sl in GROUPS.items():
        print(f"  {g:10s} MAE {r['track_mae_per_joint'][sl].mean():.4f}  max {r['track_max_per_joint'][sl].max():.4f}")
    order = np.argsort(-r["track_mae_per_joint"][ARM])[:top]
    print("  worst arm joints: " + ", ".join(f"{NAMES[i]} {r['track_mae_per_joint'][i]:.3f}" for i in order))
    print("  |raw_action - state| mean: " + ", ".join(f"{g} {v:.3f}" for g, v in r["action_state_gap"].items()))

    print("\n[smoothness]")
    print("  raw action step jump mean: " + ", ".join(f"{g} {v:.4f}" for g, v in r["raw_jump_mean"].items()))
    print("  command step jump p99:     " + ", ".join(f"{g} {v:.4f}" for g, v in r["cmd_jump_p99"].items()))
    if "chunk_jump_arm" in r:
        cj = r["chunk_jump_arm"]
        print(f"  arm max-joint jump at chunk boundary {cj['boundary_mean']:.4f} vs within chunk "
              f"{cj['within_mean']:.4f}  (x{cj['ratio']:.1f})")

    print("\n[range of motion] state range (max-min)")
    for g, sl in GROUPS.items():
        idx = range(sl.start, sl.stop)
        print(f"  {g:10s} " + " ".join(f"{NAMES[i].split('_', 1)[1][:6]}:{r['state_range'][i]:.2f}" for i in idx))
    still = [NAMES[i] for i in range(26) if r["cmd_range"][i] < 0.02]
    if still:
        print(f"  (commanded range < 0.02: {', '.join(still)})")


def plot(log, r, out_dir, freq):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, a, c, t = log["state"], log["raw_action"], log["command"], log["t"]
    stem = Path(r["file"]).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    # per-joint time series: state / raw action / command
    for g, sl in GROUPS.items():
        idx = list(range(sl.start, sl.stop))
        ncol = 2 if len(idx) > 7 else 1
        nrow = int(np.ceil(len(idx) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(7 * ncol, 1.9 * nrow), sharex=True, squeeze=False)
        for k, i in enumerate(idx):
            ax = axes[k % nrow, k // nrow] if ncol > 1 else axes[k, 0]
            ax.plot(t, s[:, i], color="#222222", lw=1.2, label="state")
            ax.plot(t, a[:, i], color="#e07b39", lw=0.8, alpha=0.8, label="raw action")
            ax.plot(t, c[:, i], color="#3a78c2", lw=0.8, ls="--", label="command")
            ax.set_ylabel(NAMES[i], fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
        for ax in axes[-1]:
            ax.set_xlabel("time (s)")
        axes[0, 0].legend(fontsize=7, loc="upper right", ncol=3)
        fig.suptitle(f"{stem} — {g}")
        fig.tight_layout()
        f = out_dir / f"{stem}_{g}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(f)

    # diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    dt = np.diff(t) * 1e3
    ax = axes[0, 0]
    ax.plot(t[1:], dt, lw=0.6, color="#3a78c2")
    ax.axhline(1e3 / freq, color="k", ls="--", lw=0.8, label=f"target {1e3 / freq:.1f} ms")
    ax.set_title("loop period (ms)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    x = np.arange(26)
    ax.bar(x - 0.2, r["track_mae_per_joint"], 0.4, label="tracking MAE (cmd vs state+lag)", color="#3a78c2")
    ax.bar(x + 0.2, r["clip_frac_per_joint"], 0.4, label="clip fraction", color="#e07b39")
    ax.set_xticks(x, [n.replace("Shoulder", "Sh").replace("Wrist", "Wr") for n in NAMES], rotation=90, fontsize=7)
    ax.set_title(f"per joint (lag {r['lag_steps']} steps)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    arm_jump = np.abs(np.diff(a[:, ARM], axis=0)).max(1)
    ax.plot(t[1:], arm_jump, lw=0.6, color="#e07b39", label="raw action")
    ax.plot(t[1:], np.abs(np.diff(c[:, ARM], axis=0)).max(1), lw=0.6, color="#3a78c2", label="command")
    ax.set_title("arm: max |Δ| per step (rad)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if r["lag_errs"]:
        ax.plot(range(1, len(r["lag_errs"]) + 1), r["lag_errs"], marker="o", color="#3a78c2")
        ax.axvline(r["lag_steps"], color="k", ls="--", lw=0.8)
    ax.set_title("arm tracking MAE vs lag (steps)")
    ax.set_xlabel("lag (steps)")
    ax.grid(alpha=0.3)
    fig.suptitle(stem)
    fig.tight_layout()
    f = out_dir / f"{stem}_diagnostics.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="deploy_*.npz file(s)")
    ap.add_argument("--frequency", type=int, default=30, help="control rate used for the deploy, Hz")
    ap.add_argument("--n-action-steps", type=int, default=10, help="actions executed per chunk during the deploy")
    ap.add_argument("--out-dir", default=None, help="where to save plots (default: <log dir>/analysis)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in args.logs:
        log, r = analyze(p, args.frequency, args.n_action_steps)
        print_report(r)
        if not args.no_plots:
            out = Path(args.out_dir) if args.out_dir else Path(p).parent / "analysis"
            for f in plot(log, r, out, args.frequency):
                print(f"plot -> {f}")
        rows.append(r)

    if len(rows) > 1:
        print("\n=== summary ===")
        print(f"{'file':32s} {'steps':>6s} {'Hz':>6s} {'clip%':>6s} {'armClip%':>8s} {'armMAE':>7s} {'lag':>4s} {'chunkX':>6s}")
        for r in rows:
            cx = r.get("chunk_jump_arm", {}).get("ratio", float("nan"))
            print(f"{r['file']:32s} {r['steps']:6d} {r['rate_hz']:6.2f} {100 * r['clip_step_frac']:6.1f} {100 * r['clip_step_frac_arm']:8.1f} "
                  f"{r['track_mae_per_joint'][ARM].mean():7.4f} {r['lag_steps']:4d} {cx:6.1f}")


if __name__ == "__main__":
    main()
