import struct
import wave
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from pocket_tts.data.audio import audio_read, stream_audio_chunks


def test_stream_audio_chunks_patches_seekable_wav_header(tmp_path: Path):
    output_file = tmp_path / "output.wav"
    samples = torch.zeros(24000)

    stream_audio_chunks(output_file, iter([samples]), sample_rate=24000)

    with wave.open(str(output_file), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnframes() == 28800


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_stream_audio_chunks_preserves_full_scale_peaks(tmp_path: Path, dtype: torch.dtype):
    output_file = tmp_path / "peaks.wav"
    samples = torch.tensor([-1.5, -1.0, 0.0, 1.0, 1.5], dtype=dtype)

    stream_audio_chunks(output_file, iter([samples]), sample_rate=24000)

    with wave.open(str(output_file), "rb") as wav_file:
        assert struct.unpack("<5h", wav_file.readframes(5)) == (-32767, -32767, 0, 32767, 32767)


def test_audio_read_uses_soundfile_for_8_bit_wav(tmp_path: Path):
    output_file = tmp_path / "silence_u8.wav"
    with wave.open(str(output_file), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(1)
        wav_file.setframerate(8000)
        wav_file.writeframes(bytes([128] * 16))

    audio, sample_rate = audio_read(output_file)

    assert sample_rate == 8000
    assert audio.shape == (1, 16)
    assert torch.allclose(audio, torch.zeros_like(audio))


def test_stream_audio_chunks_closes_the_wav_when_the_generation_fails(tmp_path: Path):
    output_file = tmp_path / "output.wav"

    def failing_chunks() -> Iterator[torch.Tensor]:
        yield torch.zeros(24000)
        yield torch.zeros(24000)
        raise RuntimeError("generation failed")

    with pytest.raises(RuntimeError, match="generation failed"):
        stream_audio_chunks(output_file, failing_chunks(), sample_rate=24000)

    # The header gives both chunks plus the 200 ms of silence, not only the first write: the
    # writer was closed before its file.
    with wave.open(str(output_file), "rb") as wav_file:
        assert wav_file.getnframes() == 52800
