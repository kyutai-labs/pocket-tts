"""Rewards for the fine-tunings in `training/rl`."""

from collections.abc import Callable

import torch

# A reward maps the rollouts of one text (waveforms at the codec's sample rate) and that text to
# one number per rollout, higher is better. Only its ranking within the group matters (the
# rewards are standardised), and it is never differentiated.
Reward = Callable[[list[torch.Tensor], str], torch.Tensor]
