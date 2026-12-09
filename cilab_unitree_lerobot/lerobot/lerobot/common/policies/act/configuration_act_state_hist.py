"""ACT that also sees the past robot-state frames.

The training policy type "act" is the upstream lerobot ACTConfig (the lerobot submodule), which only gives the
policy the current observation. Recorded shake (R_Elbow, 1.5-5 Hz) cannot be predicted in phase from one state
frame; adding the past 1-2 state frames raised a kNN phase correlation from 0.16 to 0.60 in the offline analysis.

`act_state_hist` keeps everything of ACT and adds `n_state_history`:
    observation.state for t-n_state_history, ..., t-1, t (stride: 1 dataset frame) is concatenated, oldest
    first, into the transformer encoder's single robot-state token. Cameras stay single-frame, and the VAE
    encoder still gets the current state only.

`state_history_repr` chooses how the frames enter that token:
    "concat": [s_t-n, ..., s_t-1, s_t] (normalized states as they are).
    "diff":   [s_t, (s_t - s_t-1), ..., (s_t-n+1 - s_t-n)], the differences standardized with their own
              statistics (model buffers set by the training script from the dataset and saved with the
              checkpoint). Frame-to-frame changes are tiny next to the state range, so "concat" hides them;
              in an offline MLP probe "diff" reached n10 gain 0.59 vs 0.32 for "concat" (current state only:
              0.05).

The training script loads the state history from the dataset (see scripts/run.py); at inference
ACTPolicy.select_action keeps the history itself, so the robot loop must call it every control step at the
dataset fps and call policy.reset() at the start of every episode.
"""

from dataclasses import dataclass

from lerobot.common.policies.act.configuration_act import ACTConfig
from lerobot.configs.policies import PreTrainedConfig


@PreTrainedConfig.register_subclass("act_state_hist")
@dataclass
class ACTStateHistConfig(ACTConfig):
    # Past observation.state frames given besides the current one (2 -> t-2, t-1, t).
    n_state_history: int = 2
    # How the frames are fed: "concat" or "diff" (see module docstring).
    state_history_repr: str = "concat"

    def __post_init__(self):
        super().__post_init__()
        if self.n_state_history < 1:
            raise ValueError(f"n_state_history must be >= 1 (use policy type 'act' for 0). Got {self.n_state_history}.")
        if self.state_history_repr not in ("concat", "diff"):
            raise ValueError(f"state_history_repr must be 'concat' or 'diff'. Got {self.state_history_repr!r}.")

    @property
    def state_delta_indices(self) -> list[int]:
        """Dataset frame offsets of observation.state, oldest first."""
        return list(range(-self.n_state_history, 1))
