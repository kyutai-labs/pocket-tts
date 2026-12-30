"""Clamp the speaking-rate coordinate of one transformer layer (arXiv:2609.33810)."""

import math
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from torch import nn
from typing_extensions import Self


@dataclass
class RateAxis:
    """A unit direction and the speeds measured by scripts/build_rate_axis.py."""

    layer: int
    direction: torch.Tensor
    coordinates: torch.Tensor
    speeds: torch.Tensor

    @classmethod
    def load(cls, path: Path) -> Self:
        data = safetensors.torch.load_file(path)
        return cls(int(data["layer"]), data["direction"], data["coordinates"], data["speeds"])

    def save(self, path: Path) -> None:
        safetensors.torch.save_file(
            {
                "layer": torch.tensor(self.layer),
                "direction": self.direction,
                "coordinates": self.coordinates,
                "speeds": self.speeds,
            },
            path,
        )

    def coordinate(self, speed: float) -> float:
        low, high = float(self.speeds[0]), float(self.speeds[-1])
        if not low <= speed <= high:
            raise ValueError(f"This model supports speeds {low:.3f} to {high:.3f}, got {speed}.")
        logs = self.speeds.log().numpy()
        return float(np.interp(math.log(speed), logs, self.coordinates.numpy()))


@contextmanager
def clamp(layer: nn.Module, direction: torch.Tensor, target: float) -> Generator[None, None, None]:
    direction = direction.to(next(layer.parameters()))

    def set_rate(_mod: nn.Module, _args: tuple[object, ...], output: torch.Tensor) -> torch.Tensor:
        offset = target - output @ direction
        return output + offset[..., None] * direction

    with layer.register_forward_hook(set_rate):
        yield
