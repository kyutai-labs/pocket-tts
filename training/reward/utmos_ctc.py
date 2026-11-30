"""Differentiable rewards: UTMOS, and the CTC log-likelihood of the text under a frozen
character-level ASR. Only texts the ASR can score get one: it cannot score digits or symbols,
whose spoken form is unknown."""

import re
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from pocket_tts.models.mimi import MimiModel, build_mimi
from pocket_tts.utils.config import load_config
from pocket_tts.utils.utils import download_if_necessary
from pocket_tts.utils.weights_loading import get_mimi_state_dict
from training.args import ReflArgs
from training.modules.utils import disable_grad, stamp_state_names

UNSCORABLE = re.compile(r"[\d@/_#%$&+=*<>\\|~^]")


class UtmosCtc:
    """The frozen scorers, and the Mimi that decodes the rollouts for them."""

    def __init__(self, ra: ReflArgs, device: torch.device, mimi: MimiModel):
        try:
            import torchaudio
            from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC
            from utmos_pytorch import UTMOSScoreTorch
        except ImportError as e:
            raise ImportError(
                f"refl needs utmos-pytorch, transformers and torchaudio ({e}); they are in the "
                "dev dependency group: uv sync"
            ) from e

        self.mimi = mimi
        if ra.reward_decoder:
            config = load_config(Path(ra.reward_decoder))
            weights = config.mimi.weights_path or config.weights_path
            assert weights, f"{ra.reward_decoder} names no Mimi weights"
            self.mimi = build_mimi(config.mimi)
            self.mimi.load_state_dict(get_mimi_state_dict(download_if_necessary(weights)))
            self.mimi.to(device).eval()
            stamp_state_names(self.mimi)
            disable_grad(self.mimi)
        self.resample = partial(
            torchaudio.functional.resample, orig_freq=self.mimi.sample_rate, new_freq=16000
        )
        self.utmos = UTMOSScoreTorch(device=str(device)).model
        self.ctc = Wav2Vec2ForCTC.from_pretrained(ra.ctc_model).to(device).eval()  # ty: ignore[invalid-argument-type]
        disable_grad(self.utmos)
        disable_grad(self.ctc)
        # cuDNN's RNN backward refuses eval mode; the single-layer LSTM has no dropout.
        for m in self.utmos.modules():
            if isinstance(m, torch.nn.LSTM):
                m.train()
        self.vocab = Wav2Vec2CTCTokenizer.from_pretrained(ra.ctc_model).get_vocab()
        self.blank = self.ctc.config.pad_token_id

    def utmos_score(self, wav16: torch.Tensor) -> torch.Tensor:
        x = wav16[None, None]
        one = torch.ones(1, dtype=torch.int, device=x.device)
        return self.utmos(x, domains=0 * one, judge_id=288 * one).mean() * 2 + 3

    def ctc_targets(self, text: str) -> list[int] | None:
        """Character targets; None when the text has digits or symbols."""
        if UNSCORABLE.search(text):
            return None
        t = re.sub(r"[^A-Z']+", " ", text.upper().replace("’", "'")).strip()
        return [self.vocab["|" if c == " " else c] for c in t] or None

    def ctc_loss(self, wav16: torch.Tensor, tgt: list[int]) -> torch.Tensor:
        """Per-character CTC negative log-likelihood of the target text."""
        x = (wav16 - wav16.mean()) / torch.sqrt(wav16.var() + 1e-7)
        logp = self.ctc(x[None]).logits.float().log_softmax(-1)[0]
        return F.ctc_loss(
            logp[:, None],
            torch.tensor(tgt, device=logp.device)[None],
            torch.tensor([logp.shape[0]]),
            torch.tensor([len(tgt)]),
            blank=self.blank,
            reduction="sum",
            zero_infinity=True,
        ) / len(tgt)
