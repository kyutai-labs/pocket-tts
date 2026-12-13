import torch

from pocket_tts.data.audio_utils import end_on_pause

SR = 24000


def test_end_on_pause_trims_fades_and_pads():
    speech = torch.sin(torch.arange(SR) / 5.0)[None]  # 1 s of tone
    fade = int(0.02 * SR)
    for tail in (0, SR // 2):  # a prompt stopping on speech, and one with 0.5 s of silence
        wav = torch.cat([speech, torch.zeros(1, tail)], dim=-1)
        out = end_on_pause(wav, SR, pause_sec=0.2)
        assert out.shape == (1, SR + int(0.2 * SR))
        assert torch.equal(out[:, : SR - fade], speech[:, : SR - fade])
        assert out[:, SR - 1].abs() < 1e-6
        assert out[:, SR:].abs().max() == 0


def test_end_on_pause_silent_input_is_returned_whole():
    wav = torch.zeros(1, 100)
    assert end_on_pause(wav, SR).shape[-1] >= 100


def test_end_on_pause_keeps_speech_in_partial_frame():
    frame = SR // 50
    length = frame + frame // 2
    speech = torch.ones(1, length)
    out = end_on_pause(speech, SR)
    assert out.shape == (1, length + int(0.08 * SR))
    assert torch.equal(out[:, : length - frame], speech[:, :-frame])
    assert torch.allclose(out[0, length - frame : length], torch.linspace(1, 0, frame))
    assert out[:, length:].count_nonzero() == 0


def test_end_on_pause_trims_silent_partial_frame():
    frame = SR // 50
    speech = torch.ones(1, frame)
    wav = torch.cat([speech, torch.zeros(1, frame // 2)], dim=-1)
    assert torch.equal(end_on_pause(wav, SR), end_on_pause(speech, SR))
