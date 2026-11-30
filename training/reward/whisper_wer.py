"""Word error rate under Whisper, a `Reward` (not differentiable)."""

from functools import partial

import jiwer
import torch


class WhisperWER:
    """Reward = minus the Whisper WER against the text, capped at 100%; an empty transcript is a
    full error."""

    def __init__(self, asr: str, sample_rate: int, device: torch.device):
        import torchaudio
        from transformers import pipeline
        from whisper_normalizer.english import EnglishTextNormalizer

        self.norm = EnglishTextNormalizer()
        # English only, no timestamps: cheaper than the eval's long-form decoding.
        self.asr = pipeline(
            "automatic-speech-recognition", model=asr, device=device, torch_dtype=torch.float16
        )
        self.resample = partial(
            torchaudio.functional.resample, orig_freq=sample_rate, new_freq=16000
        )

    def __call__(self, wavs: list[torch.Tensor], text: str) -> torch.Tensor:
        ref = self.norm(text)
        if not ref:  # nothing to recognise: no signal
            return torch.zeros(len(wavs))
        hyps = [
            o["text"]
            for o in self.asr(
                [
                    {"array": self.resample(w.float()).cpu().numpy(), "sampling_rate": 16000}
                    for w in wavs
                ],  # ty: ignore[invalid-argument-type]
                batch_size=32,
                generate_kwargs={"language": "en", "task": "transcribe", "max_new_tokens": 160},
            )
        ]
        return -torch.tensor(
            [min(1.0, jiwer.wer(ref, h)) if h else 1.0 for h in map(self.norm, hyps)]
        )
