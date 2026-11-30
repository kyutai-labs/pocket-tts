"""Reward fine-tuning (ReFL / DRaFT style): differentiable rewards through the sampler head and
the Mimi decoder.

The model is rolled out without gradients. The generated frames are then the teacher-forced
context of one backbone pass with gradients, the sampler head is re-applied on the rollout's own
noise (its output is the rollout itself, now differentiable), the frozen Mimi decoder turns it
into audio, and the rewards are backpropagated: UTMOS, and the CTC log-likelihood of the text
under a frozen character-level ASR.

Only rows whose text the ASR can score are rolled out: it cannot score digits or symbols, whose
spoken form is unknown.
"""

import random
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F

from pocket_tts.modules.stateful_module import init_states
from training.args import ReflArgs
from training.eval.librispeech import MIN_FRAMES
from training.modules.model import TrainableTTS
from training.reward.utmos_ctc import UtmosCtc


def refl_loss(
    model: TrainableTTS,
    decode_text: Callable[[list[int]], str],
    text_tokens: list[torch.Tensor],
    voice: torch.Tensor,  # [B, Tv, C] voice prompt latents
    num_voice_prompt_frames: torch.Tensor,  # [B]
    mask: torch.Tensor,  # [B, T] the real rows' valid frames
    rewards: UtmosCtc,
    ra: ReflArgs,
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    """Roll out up to ra.rows scorable rows; return (weighted reward loss or None, stats)."""
    fl, mimi = model.flow_lm, rewards.mimi
    device = voice.device
    targets = [rewards.ctc_targets(decode_text(t.tolist())) for t in text_tokens]
    scorable = [(b, t) for b, t in enumerate(targets) if t is not None][: ra.rows]
    rows = [b for b, _ in scorable]
    stats = {"refl_rows": torch.tensor(float(len(rows)))}
    if not rows:
        return None, stats
    R = len(rows)
    toks = [text_tokens[b] for b in rows]
    voice, nvf = voice[rows], num_voice_prompt_frames[rows]
    max_frames = int(ra.max_sec * mimi.frame_rate)
    noises: list[torch.Tensor] = []
    outs = model.generate(
        toks,
        [voice[b, : int(nvf[b])] for b in range(R)],
        max_frames=max_frames,
        temp=ra.temp,
        noises=noises,
    )
    lens = [o.shape[0] for o in outs]
    ok = [MIN_FRAMES <= n < max_frames for n in lens]
    gen = torch.tensor(lens, device=device, dtype=torch.float)
    stats["refl_ok"] = torch.tensor(sum(ok) / R)  # rows that emitted EOS in time
    stats["refl_len_ratio"] = (gen / mask[rows].sum(1)).mean()  # rollout / real utterance length
    if not any(ok):
        return None, stats

    T = max(lens)
    lat = torch.stack([F.pad(o, (0, 0, 0, T - o.shape[0])) for o in outs])
    norm = (lat - fl.emb_mean) / fl.emb_std
    noise = torch.stack(noises[:T], dim=1)
    lens_t = torch.tensor(lens, device=device)
    valid = torch.arange(T, device=device)[None, :] < lens_t[:, None]
    z = model.backbone_z(fl, norm, toks, voice, nvf, cfg_dropout=False)
    x = model.flow.decode(partial(fl.flow_net, z.float()), noise.float(), 1)
    stats["refl_parity"] = (x.detach() - norm)[valid].abs().max()  # ~0: x is the rollout
    # Frames past a row's end repeat its last frame; the decoder is causal, so they
    # cannot reach the row's own samples, which are cut at its length.
    last = norm[torch.arange(R, device=device), (lens_t - 1).clamp(min=0)]
    x = torch.where(valid[..., None], x, last[:, None])
    ratio = round(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, R, (T + MIN_FRAMES) * ratio)
    audio = mimi.decode_from_latent(x * fl.emb_std + fl.emb_mean, state)[:, 0]

    moses, ctcs = [], []
    for b in range(R):
        if not ok[b]:
            continue
        w16 = rewards.resample(
            audio[b, random.randint(0, ra.max_shift) : lens[b] * mimi.frame_size]
        )
        with torch.set_grad_enabled(ra.utmos_weight > 0):
            moses.append(rewards.utmos_score(w16))
        with torch.set_grad_enabled(ra.ctc_weight > 0):
            ctcs.append(rewards.ctc_loss(w16, scorable[b][1]))
    mos, ctc = torch.stack(moses).mean(), torch.stack(ctcs).mean()
    stats["refl_utmos"], stats["refl_ctc"] = mos.detach(), ctc.detach()
    return ra.ctc_weight * ctc - ra.utmos_weight * mos, stats
