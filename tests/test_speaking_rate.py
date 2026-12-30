from collections.abc import Generator
from typing import cast

import pytest
import torch

from pocket_tts import TTSModel

TEXT = "The train was late again, so he read the whole newspaper twice while waiting."


def test_normal_speed_preserves_audio():
    model = TTSModel.load_model()
    assert model.speed == 1.0
    model.max_decoder_frames_per_call = 1  # Keep decoder batching independent of thread timing.
    state = model.get_state_for_audio_prompt("alba")
    torch.manual_seed(42)
    normal = model.generate_audio(state, TEXT)
    model.speed = 0.8
    model.speed = 1.0
    torch.manual_seed(42)
    assert torch.equal(normal, model.generate_audio(state, TEXT))


def test_speed_changes_duration():
    model = TTSModel.load_model()
    state = model.get_state_for_audio_prompt("alba")
    model.speed = 0.8
    torch.manual_seed(42)
    slow = model.generate_audio(state, TEXT)
    model.speed = 1.2
    torch.manual_seed(42)
    assert slow.numel() > model.generate_audio(state, TEXT).numel()


def test_speed_requires_calibration():
    model = TTSModel.load_model()
    for speed in (0.1, 2.0):
        with pytest.raises(ValueError, match="speed"):
            model.speed = speed
    model.has_custom_weights = True
    with pytest.raises(ValueError, match="rate axis"):
        model.speed = 0.9


def test_closing_stream_removes_rate_hook():
    model = TTSModel.load_model()
    model.speed = 0.8
    layer = model.flow_lm.transformer.layers[4]
    state = model.get_state_for_audio_prompt("alba")
    stream = cast(Generator[torch.Tensor, None, None], model.generate_audio_stream(state, TEXT))
    try:
        next(stream)
        assert layer._forward_hooks
    finally:
        stream.close()
    assert not layer._forward_hooks
