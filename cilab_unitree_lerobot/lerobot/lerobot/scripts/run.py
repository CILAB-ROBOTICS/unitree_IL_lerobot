import logging
import time
from contextlib import nullcontext
from pprint import pformat
from typing import Any

import torch
from termcolor import colored
from torch.amp import GradScaler
from torch.optim import Optimizer

from lerobot.common.datasets.factory import make_dataset
from cilab_unitree_lerobot.lerobot.lerobot.common.datasets.sampler import EpisodeAwareSampler
from lerobot.common.datasets.utils import check_delta_timestamps, cycle, get_delta_indices
from lerobot.common.envs.factory import make_env
from lerobot.common.optim.factory import make_optimizer_and_scheduler
from cilab_unitree_lerobot.lerobot.lerobot.common.policies.factory import make_policy
from lerobot.common.policies.pretrained import PreTrainedPolicy
from lerobot.common.policies.utils import get_device_from_parameters
from lerobot.common.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.common.utils.random_utils import set_seed
from lerobot.common.utils.train_utils import (
    get_step_checkpoint_dir,
    get_step_identifier,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.common.utils.utils import (
    format_big_number,
    get_safe_torch_device,
    has_method,
    init_logging,
)
from lerobot.common.utils.wandb_utils import WandBLogger
from lerobot.configs import parser
from cilab_unitree_lerobot.lerobot.lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts.eval import eval_policy

from unitree_lerobot.lerobot.lerobot.scripts.train import update_policy

from cilab_unitree_lerobot.lerobot.lerobot.scripts.configs.preprocessing import train_test_split


@torch.no_grad()
def evaluate_on_val(
    policy,
    val_dataloader,
    device,
    use_amp,
):
    policy.eval()
    val_loss_meter = AverageMeter("val_loss", ":.3f")

    for batch in val_dataloader:
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type) if use_amp else nullcontext():
            output = policy(batch)
            if isinstance(output, dict):
                loss = output["loss"]
            elif isinstance(output, tuple):
                loss = output[0]
            else:
                loss = output
        val_loss_meter.update(loss.item(), n=batch[list(batch.keys())[0]].shape[0])

    policy.train()
    return val_loss_meter.avg


def add_state_history(dataset, state_delta_indices: list[int]) -> None:
    """Load observation.state at the given frame offsets (e.g. [-2, -1, 0]) for act_state_hist; other keys keep
    their delta_timestamps. Frames before the episode start are clamped to its first frame."""
    key = "observation.state"
    delta_timestamps = dict(dataset.delta_timestamps or {})
    delta_timestamps[key] = [i / dataset.fps for i in state_delta_indices]
    check_delta_timestamps(delta_timestamps, dataset.fps, dataset.tolerance_s)
    dataset.delta_timestamps = delta_timestamps
    dataset.delta_indices = get_delta_indices(delta_timestamps, dataset.fps)
    logging.info(f"State history: {key} frame offsets {state_delta_indices}")


def compute_state_diff_stats(dataset, policy) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean/std of the normalized observation.state's frame-to-frame difference within episodes (all
    episodes, like the dataset stats used for normalization)."""
    hf = dataset.hf_dataset.with_format("torch", columns=["observation.state", "episode_index"])
    state = torch.stack(list(hf["observation.state"])).float()
    ep = torch.stack(list(hf["episode_index"])).long().reshape(-1)
    state = policy.normalize_inputs({"observation.state": state.to(get_device_from_parameters(policy))})[
        "observation.state"
    ].cpu()
    same_ep = ep[1:] == ep[:-1]
    diffs = (state[1:] - state[:-1])[same_ep]
    return diffs.mean(0), diffs.std(0)


@parser.wrap()
def train(cfg: TrainPipelineConfig):
    cfg.validate()
    logging.info(pformat(cfg.to_dict()))

    if cfg.wandb.enable and cfg.wandb.project:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed)

    # Check device is available
    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("Creating dataset")
    dataset = make_dataset(cfg)
    if getattr(cfg.policy, "n_state_history", 0) > 0:
        add_state_history(dataset, cfg.policy.state_delta_indices)

    # Split dataset by episodes
    val_ratio = 0.3
    train_eps, val_eps = train_test_split(dataset, val_ratio)

    # Create environment used for evaluating checkpoints during training on simulation data.
    # On real-world data, no need to create an environment as evaluations are done outside train.py,
    # using the eval.py instead, with gym_dora environment and dora-rs.
    eval_env = None
    if cfg.eval_freq > 0 and cfg.env is not None:
        logging.info("Creating env")
        eval_env = make_env(cfg.env, n_envs=cfg.eval.batch_size)

    logging.info("Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
        exclude_features=cfg.exclude_input_features,
    )
    if cfg.freeze_vision_backbone and getattr(getattr(policy, "model", None), "backbone", None) is not None:
        for p in policy.model.backbone.parameters():
            p.requires_grad_(False)
        logging.info("Froze camera backbone (model.backbone); it is excluded from the optimizer.")
    if getattr(cfg.policy, "state_history_repr", "concat") == "diff" and not (cfg.resume or cfg.policy.pretrained_path):
        diff_mean, diff_std = compute_state_diff_stats(dataset, policy)
        policy.model.set_state_diff_stats(diff_mean, diff_std)
        logging.info(f"State diff stats set: std range [{diff_std.min():.3g}, {diff_std.max():.3g}]")

    logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    grad_scaler = GradScaler(device.type, enabled=cfg.policy.use_amp)

    step = 0  # number of policy updates (forward + backward + optim)
    eval_step = 0

    if cfg.resume:
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)

    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())

    logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
    if cfg.env is not None:
        logging.info(f"{cfg.env.task=}")
    logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
    logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
    logging.info(f"{dataset.num_episodes=}")
    logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
    logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # create dataloader for offline training
    shuffle = False
    train_sampler = EpisodeAwareSampler(
        dataset.episode_data_index,
        episode_indices_to_use=train_eps,
        drop_n_last_frames=1,
        shuffle=cfg.shuffle_train,
    )

    train_dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=train_sampler,
        pin_memory=device.type != "cpu",
        drop_last=False,
    )
    dl_iter = cycle(train_dataloader)

    # create dataloader for offline validation
    val_sampler = EpisodeAwareSampler(
        dataset.episode_data_index,
        episode_indices_to_use=val_eps,
        drop_n_last_frames=1,
        shuffle=False,
    )

    val_dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=val_sampler,
        pin_memory=device.type != "cpu",
        drop_last=False,
    )

    logging.info(f"Sampler length (num frames): {len(train_sampler)}")
    logging.info(f"Sampler length (num frames): {len(val_sampler)}")

    policy.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }

    val_metrics = {
        "val_loss": AverageMeter("val_loss", ":.3f"),
    }

    train_tracker = MetricsTracker(
        cfg.batch_size, dataset.num_frames, dataset.num_episodes, train_metrics, initial_step=step
    )

    logging.info("Start offline training on a fixed dataset")
    for _ in range(step, cfg.steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device, non_blocking=True)

        train_tracker, output_dict = update_policy(
            train_tracker,
            policy,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            grad_scaler=grad_scaler,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.policy.use_amp,
        )

        # Note: eval and checkpoint happens *after* the `step`th training update has completed, so we
        # increment `step` here.
        step += 1
        eval_step += 1

        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps
        is_eval_step = cfg.eval_freq > 0 and eval_step % cfg.eval_freq == 0

        if is_eval_step:
            val_loss = evaluate_on_val(
                policy,
                val_dataloader,
                device,
                use_amp=cfg.policy.use_amp,
            )
            logging.info(f"[valid] step={step} val_loss={val_loss:.4f}")
            if wandb_logger:
                wandb_logger.log_dict({"loss": val_loss}, step=eval_step, mode="eval")

        if is_log_step:
            logging.info(train_tracker)
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            logging.info(f"Checkpoint policy after step {step}")
            checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
            save_checkpoint(checkpoint_dir, step, cfg, policy, optimizer, lr_scheduler)
            update_last_checkpoint(checkpoint_dir)
            if wandb_logger:
                wandb_logger.log_policy(checkpoint_dir)
        '''
        if cfg.env and is_eval_step:
            step_id = get_step_identifier(step, cfg.steps)
            logging.info(f"Eval policy at step {step}")
            with (
                torch.no_grad(),
                torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext(),
            ):
                eval_info = eval_policy(
                    eval_env,
                    policy,
                    cfg.eval.n_episodes,
                    videos_dir=cfg.output_dir / "eval" / f"videos_step_{step_id}",
                    max_episodes_rendered=4,
                    start_seed=cfg.seed,
                )

            eval_metrics = {
                "avg_sum_reward": AverageMeter("∑rwrd", ":.3f"),
                "pc_success": AverageMeter("success", ":.1f"),
                "eval_s": AverageMeter("eval_s", ":.3f"),
            }
            eval_tracker = MetricsTracker(
                cfg.batch_size, dataset.num_frames, dataset.num_episodes, eval_metrics, initial_step=step
            )
            eval_tracker.eval_s = eval_info["aggregated"].pop("eval_s")
            eval_tracker.avg_sum_reward = eval_info["aggregated"].pop("avg_sum_reward")
            eval_tracker.pc_success = eval_info["aggregated"].pop("pc_success")
            logging.info(eval_tracker)
            if wandb_logger:
                wandb_log_dict = {**eval_tracker.to_dict(), **eval_info}
                wandb_logger.log_dict(wandb_log_dict, step, mode="eval")
                wandb_logger.log_video(eval_info["video_paths"][0], step, mode="eval")
        '''
    #if eval_env:
    #    eval_env.close()
    #logging.info("End of training")


if __name__ == "__main__":
    init_logging()
    train()
