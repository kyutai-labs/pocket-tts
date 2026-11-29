"""Gaussian Z RL: GRPO on the backbone output z.

The policy is a Gaussian on z: the rollouts (no gradient) feed z_t + sigma * eps_t to the frozen
sampler head, with one fresh eps_t per frame, and the sampled latent is fed back as usual. Each
step rolls out `group` samples of one text with one voice; the reward of a rollout is minus the
Whisper WER of its decoded audio (capped at 100%), standardised within the group. One
teacher-forced backbone pass over the rollouts then gives z with gradients, and the policy
gradient is the score function of N(z, sigma^2): d log N(Z; z, sigma^2) / dz = eps / sigma at the
rollout's Z = z + sigma * eps. No gradient goes through the head, the codec or the ASR.

The anchor keeps the backbone near the frozen teacher: the squared distance between z and the
teacher's guidance-combined z on the same rollout context, on every rolled-out row, plus a few
rows of ordinary texts (no noise on z, no reward) that get only the anchor.
"""

import random
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jiwer
import torch
import torch.nn.functional as F

from pocket_tts.models.mimi import MimiModel
from pocket_tts.modules.stateful_module import init_states
from training.args import RLArgs
from training.eval.librispeech import MIN_FRAMES
from training.modules.model import TrainableTTS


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
    """The training texts, the frozen ASR, and the loss of one step."""

    def __init__(
        self,
        ra: RLArgs,
        mimi: MimiModel,
        tokenize: Callable[[str], list[int]],
        device: torch.device,
    ):
        import torchaudio
        from transformers import pipeline
        from whisper_normalizer.english import EnglishTextNormalizer

        self.ra, self.mimi, self.tokenize = ra, mimi, tokenize
        self.norm = EnglishTextNormalizer()
        # English only, no timestamps: cheaper than the eval's long-form decoding.
        self.asr = pipeline(
            "automatic-speech-recognition", model=ra.asr, device=device, torch_dtype=torch.float16
        )
        self.resample = partial(
            torchaudio.functional.resample, orig_freq=mimi.sample_rate, new_freq=16000
        )

        def lines(path: str) -> list[str]:
            if not path:
                return []
            out = [t.strip() for t in Path(path).read_text().splitlines() if self.norm(t)]
            assert out, f"no text in {path}"
            return out

        self.texts, self.anchor_texts = lines(ra.text_file), lines(ra.anchor_text_file)

    def wer(self, lats: list[torch.Tensor], text: str) -> torch.Tensor:
        """Capped WER of each rollout against `text`; an empty transcript is a full error."""
        wavs = [self.resample(w.float()).cpu().numpy() for w in decode(self.mimi, lats)]
        hyps = [
            o["text"]
            for o in self.asr(
                [{"array": w, "sampling_rate": 16000} for w in wavs],  # ty: ignore[invalid-argument-type]
                batch_size=32,
                generate_kwargs={"language": "en", "task": "transcribe", "max_new_tokens": 160},
            )
        ]
        ref = self.norm(text)
        return torch.tensor(
            [min(1.0, jiwer.wer(ref, h)) if h else 1.0 for h in map(self.norm, hyps)]
        )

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
        eps = torch.randn(max_frames, R, fl.out_eos.in_features, device=device)
        eps[:, G:] = 0  # anchor rows: clean rollouts
        outs = model.generate(
            toks,
            [voice[b, : int(nvf[b])] for b in range(R)],
            max_frames=max_frames,
            temp=ra.temp,
            z_noise=ra.sigma * eps,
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
        wer = self.wer([outs[keep[j]] for j in hard], text) if hard else torch.zeros(0)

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
            adv = group_advantages(-wer.to(device), L[h], torch.zeros_like(h))
            e = eps[:T, kb[h]].transpose(0, 1)
            loss = loss + ra.rl_weight * surrogate(z[h], e, adv, L[h], ra.sigma)
            stats.update(rl_wer=wer.mean(), rl_wer_sd=wer.std(unbiased=False))
        return loss, stats
