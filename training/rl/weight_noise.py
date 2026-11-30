"""Exploration by noise on the backbone weights (`rl.weight_noise` > 0) instead of on z.

Each rollout runs the backbone with its own weights W + d on every Linear of the transformer,
input_linear and z_proj (the sampler and EOS heads stay clean); d has std weight_noise * RMS(W)
and comes in mirrored pairs (+d, -d). The rollout's backbone output z' is what the heads read; the
policy loss pulls the trained model's z onto z' where the advantage is positive.
"""

import contextlib

import torch
import torch.nn as nn

from training.modules.model import TrainableTTS


class WeightNoise:
    """Within `with`, row b of the batch runs every module of `mods` with W + d[b]."""

    def __init__(self, mods: list[nn.Linear], frac: float, rows: int):
        assert rows % 2 == 0, "mirrored pairs need an even number of rows"
        self.mods, self.hooks, self.d = mods, [], []
        for m in mods:
            W = m.weight.detach()
            e = torch.randn(rows // 2, *W.shape, device=W.device, dtype=torch.bfloat16)
            s = frac * float(W.float().square().mean().sqrt())
            self.d.append(s * torch.stack([e, -e], 1).flatten(0, 1))  # [rows, out, in]

    def __enter__(self) -> "WeightNoise":
        def hook(x: torch.Tensor, out: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
            x = x.expand(d.shape[0], *x.shape[1:])  # [rows or 1, ..., in]
            y = torch.bmm(x.reshape(d.shape[0], -1, x.shape[-1]).to(d.dtype), d.transpose(1, 2))
            return out + y.reshape(*x.shape[:-1], -1).to(out.dtype)

        for m, d in zip(self.mods, self.d):
            self.hooks.append(m.register_forward_hook(lambda _, i, o, d=d: hook(i[0], o, d)))
        return self

    def __exit__(self, *_: object) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks, self.d = [], []  # frees the weight copies


def rollouts(
    model: TrainableTTS,
    toks: list[torch.Tensor],
    voices: list[torch.Tensor],
    noisy: int,
    frac: float,
    chunk: int,
    max_frames: int,
    temp: float,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """The first `noisy` rows in chunks of `chunk` rows, each chunk with its own weight noise, then
    the other rows clean. Returns the latents and z' [B, T, D] (zeros past each row's end)."""
    fl = model.flow_lm
    mods = [m for m in fl.transformer.modules() if isinstance(m, nn.Linear)] + [fl.input_linear]
    mods += [fl.z_proj] if fl.z_proj is not None else []
    spans = [(a, min(a + chunk, noisy)) for a in range(0, noisy, chunk)]
    outs, zs = [], []
    for a, b in spans + ([(noisy, len(toks))] if noisy < len(toks) else []):
        z_log: list[torch.Tensor] = []
        with WeightNoise(mods, frac, b - a) if a < noisy else contextlib.nullcontext():
            outs += model.generate(
                toks[a:b], voices[a:b], max_frames=max_frames, temp=temp, z_log=z_log
            )
        zs.append(torch.stack(z_log, 1))
    T = max(z.shape[1] for z in zs)
    return outs, torch.cat([nn.functional.pad(z, (0, 0, 0, T - z.shape[1])) for z in zs])


def pull_loss(
    z: torch.Tensor,  # [N, T, D] the trained model's z on the rollouts, with gradients
    zp: torch.Tensor,  # [N, T, D] the rollouts' perturbed z'
    adv: torch.Tensor,  # [N]
    lens: torch.Tensor,  # [N] valid frames per row
    s: float,
) -> torch.Tensor:
    """mean_n A_n * mean_t |z_nt - z'_nt|^2 / (2 s^2)."""
    valid = torch.arange(z.shape[1], device=z.device)[None] < lens[:, None]
    d2 = (z.float() - zp.float()).square().sum(-1) * valid
    return (adv * d2.sum(1) / lens).mean() / (2 * s * s)
