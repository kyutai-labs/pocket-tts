"""Gaussian Z RL: GRPO on the backbone output z.

The policy is a Gaussian on z: the rollouts (no gradient) feed z_t + sigma * eps_t to the frozen
sampler head, with one fresh eps_t per frame, and the sampled latent is fed back as usual. Each
step rolls out `group` samples of one text with one voice; each rollout's decoded audio gets a
reward (any function of the audio and the text, see `training/reward`; `WhisperWER` is the one we
used), standardised within the group. One teacher-forced backbone pass over the rollouts then gives
z with gradients, and the policy gradient is the score function of N(z, sigma^2):
d log N(Z; z, sigma^2) / dz = eps / sigma at the rollout's Z = z + sigma * eps. No gradient goes
through the head, the codec or the reward, so the reward needs not be differentiable.

The anchor keeps the backbone near the frozen teacher: the squared distance between z and the
teacher's guidance-combined z on the same rollout context, on every rolled-out row, plus a few
rows of ordinary texts (no noise on z, no reward) that get only the anchor. Both policies are
Gaussians with the same sigma, so their KL is this squared distance summed over the D dimensions
of z and divided by 2 sigma^2; we take the mean over dimensions, and the constant D / (2 sigma^2)
is absorbed in anchor_weight.

With `rl.weight_noise` > 0 the rollouts explore with noise on the backbone weights instead: each
rollout runs its own perturbed copy of the backbone, whose output z' takes the place of
z + sigma * eps above, and the loss is the same with eps = (z' - z) / sigma.
"""

import contextlib
import random
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from pocket_tts.models.mimi import MimiModel
from pocket_tts.modules.stateful_module import init_states
from training.args import RLArgs
from training.eval.librispeech import MIN_FRAMES
from training.modules.model import TrainableTTS
from training.reward import Reward


def group_advantages(
    rewards: torch.Tensor,  # [N]
    lens: torch.Tensor,  # [N] rollout lengths in frames
    groups: torch.Tensor,  # [N] group id of each rollout
) -> torch.Tensor:
    """Rewards standardised within each group, every frame weighing the same (a rollout of len
    frames counts len times in the mean and the standard deviation); 0 in a group of one."""
    adv = torch.zeros_like(rewards)
    for g in groups.unique():
        m = groups == g
        if m.sum() < 2:
            continue
        r, w = rewards[m], lens[m] / lens[m].sum()
        mean = (w * r).sum()
        std = (w * (r - mean).square()).sum().sqrt().clamp(min=1e-4)
        adv[m] = (r - mean) / std
    return adv


def surrogate(
    z: torch.Tensor,  # [N, T, D] backbone output, with gradients
    eps: torch.Tensor,  # [N, T, D] the rollouts' unit noise on z
    adv: torch.Tensor,  # [N]
    lens: torch.Tensor,  # [N] valid frames per row
    sigma: float,
) -> torch.Tensor:
    """-sum_t A_n (eps_nt . z_nt) / sigma / len_n, averaged over rows: its gradient wrt z_nt is
    -A_n eps_nt / sigma / len_n / N, minus the advantage times the score function."""
    valid = torch.arange(z.shape[1], device=z.device)[None] < lens[:, None]
    lp = (eps * z.float()).sum(-1) / sigma * valid
    return -(adv * lp.sum(1) / lens).mean()


@contextlib.contextmanager
def weight_noise(backbone: Sequence[nn.Module], frac: float, rows: int) -> Iterator[None]:
    """Within `with`, row b of a batch of `rows` runs every Linear of `backbone` with its own
    weight W + d[b]: d has std frac * RMS(W) and comes in mirrored pairs (row b and row
    b + rows / 2 get +d and -d). frac 0: no noise."""
    assert rows % 2 == 0 or not frac, "mirrored pairs need an even number of rows"
    mods = [m for root in backbone for m in root.modules() if isinstance(m, nn.Linear)]
    hooks = []
    for m in mods if frac else []:
        W = m.weight.detach().float()
        e = torch.randn(rows // 2, *W.shape, device=W.device, dtype=torch.bfloat16)
        d = frac * float(W.square().mean().sqrt()) * torch.cat([e, -e])  # [rows, out, in]
        hooks.append(
            m.register_forward_hook(
                lambda _, i, o, d=d: o + torch.einsum("b...i,boi->b...o", i[0].to(d.dtype), d).to(o)
            )
        )
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def decode(mimi: MimiModel, lats: list[torch.Tensor], bs: int = 8) -> list[torch.Tensor]:
    """[T_i, C] latents to waveforms, in length-sorted batches; rows are padded by repeating
    their last frame (the decoder is causal, so the padding cannot reach a row's own samples)."""
    order = sorted(range(len(lats)), key=lambda i: len(lats[i]))
    ratio = round(mimi.encoder_frame_rate / mimi.frame_rate)
    wavs: list[torch.Tensor] = [torch.empty(0)] * len(lats)
    for j in range(0, len(order), bs):
        idx = order[j : j + bs]
        T = len(lats[idx[-1]])
        x = torch.stack(
            [torch.cat([lats[i], lats[i][-1:].expand(T - len(lats[i]), -1)]) for i in idx]
        )
        audio = mimi.decode_from_latent(x, init_states(mimi, len(idx), (T + MIN_FRAMES) * ratio))
        for k, i in enumerate(idx):
            wavs[i] = audio[k, 0, : len(lats[i]) * mimi.frame_size]
    return wavs


class GaussianZRL:
    """The training texts, the reward, and the loss of one step."""

    def __init__(
        self, ra: RLArgs, mimi: MimiModel, tokenize: Callable[[str], list[int]], reward: Reward
    ):
        self.ra, self.mimi, self.tokenize, self.reward = ra, mimi, tokenize, reward

        def lines(path: str) -> list[str]:
            if not path:
                return []
            out = [t.strip() for t in Path(path).read_text().splitlines() if t.strip()]
            assert out, f"no text in {path}"
            return out

        self.texts, self.anchor_texts = lines(ra.text_file), lines(ra.anchor_text_file)

    def loss(
        self,
        model: TrainableTTS,
        voice: torch.Tensor,  # [B, Tv, C] the batch's voice prompt latents
        nvf: torch.Tensor,  # [B] their valid frames
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ra, fl, device = self.ra, model.flow_lm, voice.device
        G, E = ra.group, ra.anchor_rows
        text = random.choice(self.texts)
        texts = [text] * G + [random.choice(self.anchor_texts) for _ in range(E)]
        toks = [torch.tensor(self.tokenize(t), dtype=torch.long) for t in texts]
        rows = torch.tensor([0] * G + [(1 + k) % voice.shape[0] for k in range(E)], device=device)
        voice, nvf = voice[rows], nvf[rows]
        R = G + E
        max_frames = int(ra.max_sec * self.mimi.frame_rate)
        voices = [voice[b, : int(nvf[b])] for b in range(R)]
        eps = torch.randn(max_frames, R, fl.out_eos.in_features, device=device)
        eps[:, G:] = 0  # anchor rows: clean rollouts
        if ra.weight_noise > 0:
            # Each rollout holds its own copy of the backbone weights: the G rows go in chunks.
            C = ra.weight_noise_chunk
            backbone = [m for m in (fl.transformer, fl.input_linear, fl.z_proj) if m is not None]
            outs, z_pert = [], []
            for a, b in [(a, min(a + C, G)) for a in range(0, G, C)] + [(G, R)] * (E > 0):
                zs: list[torch.Tensor] = []
                with weight_noise(backbone, ra.weight_noise * (a < G), b - a):
                    outs += model.generate(
                        toks[a:b], voices[a:b], max_frames=max_frames, temp=ra.temp, z_log=zs
                    )
                z_pert += list(torch.stack(zs, 1).float())  # per row: [frames of the chunk, D]
        else:
            outs = model.generate(
                toks, voices, max_frames=max_frames, temp=ra.temp, z_noise=ra.sigma * eps
            )
        lens = [o.shape[0] for o in outs]
        keep = [b for b in range(R) if lens[b] >= MIN_FRAMES]
        stats = {
            "rl_sec": torch.tensor(sum(lens) / R / self.mimi.frame_rate),
            "rl_no_eos": torch.tensor(sum(n >= max_frames for n in lens) / R),
        }
        if not keep:
            return torch.zeros((), device=device, requires_grad=True), stats
        hard = [j for j, b in enumerate(keep) if b < G]
        rew = torch.zeros(0)
        if hard:
            rew = self.reward(decode(self.mimi, [outs[keep[j]] for j in hard]), text).float()

        T = max(lens[b] for b in keep)
        lat = torch.stack([F.pad(outs[b], (0, 0, 0, T - lens[b])) for b in keep])
        norm = (lat - fl.emb_mean) / fl.emb_std
        kb = torch.tensor(keep, device=device)
        inputs = (norm, [toks[b] for b in keep], voice[kb], nvf[kb])
        z = model.backbone_z(fl, *inputs, cfg_dropout=False)
        z_ref = model.teacher_z(*inputs)
        L = torch.tensor([lens[b] for b in keep], device=device, dtype=torch.float)
        valid = torch.arange(T, device=device)[None] < L[:, None]
        anchor = (((z.float() - z_ref.float()).square().mean(-1) * valid).sum(1) / L).mean()
        loss = ra.anchor_weight * anchor
        stats.update(
            rl_anchor=anchor.detach(), rl_z_rms=z.detach()[valid].float().square().mean().sqrt()
        )
        if hard:
            h = torch.tensor(hard, device=device)
            e, w = eps[:T, kb[h]].transpose(0, 1), L[h]
            if ra.weight_noise > 0:  # one draw per rollout: every rollout weighs the same
                zp = torch.stack(
                    [F.pad(z_pert[b][: lens[b]], (0, 0, 0, T - lens[b])) for b in kb[h].tolist()]
                )
                e, w = (zp - z[h].detach().float()) / ra.sigma, torch.ones_like(w)
            adv = group_advantages(rew.to(device), w, torch.zeros_like(h))
            loss = loss + ra.rl_weight * surrogate(z[h], e, adv, L[h], ra.sigma)
            stats.update(rl_reward=rew.mean(), rl_reward_sd=rew.std(unbiased=False))
        return loss, stats
