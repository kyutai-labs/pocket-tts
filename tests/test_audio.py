import io
import struct
import sys
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from pocket_tts.data.audio import audio_read, stream_audio_chunks


def test_stream_audio_chunks_keeps_stdout_open(monkeypatch: pytest.MonkeyPatch):
    stdout = io.TextIOWrapper(io.BytesIO())
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stdout)
        stream_audio_chunks("-", iter([torch.zeros(24000)]), sample_rate=24000)

    assert not stdout.closed
    stdout.buffer.seek(0)
    with wave.open(stdout.buffer, "rb") as wav_file:
        assert wav_file.getnframes() == 28800


def test_stream_audio_chunks_flushes_each_chunk_to_a_pipe():
    """A reader of a pipe gets each chunk as soon as it is written, not when the buffer fills."""

    class Pipe(io.BytesIO):
        def __init__(self):
            super().__init__()
            self.flushed_sizes: list[int] = []

        def seekable(self) -> bool:
            return False

        def flush(self):
            self.flushed_sizes.append(len(self.getvalue()))

    pipe = Pipe()
    stream_audio_chunks(pipe, iter([torch.zeros(2400), torch.zeros(2400)]), sample_rate=24000)

    # Flushed with the header and the first chunk, then with the second chunk.
    assert pipe.flushed_sizes[:2] == [44 + 4800, 44 + 9600]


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


@pytest.mark.parametrize(
    ("subtype", "file_format"), [("FLOAT", "WAV"), ("ULAW", "WAV"), ("PCM_16", "WAVEX")]
)
def test_audio_read_uses_soundfile_when_wave_cannot_open_the_file(
    tmp_path: Path, subtype: str, file_format: str
):
    output_file = tmp_path / "prompt.wav"
    stereo = np.tile(np.array([[0.25, 0.75]], dtype=np.float32), (16, 1))
    sf.write(output_file, stereo, 24000, subtype=subtype, format=file_format)

    audio, sample_rate = audio_read(output_file)

    assert sample_rate == 24000
    assert audio.shape == (1, 16)
    assert torch.allclose(audio, torch.full((1, 16), 0.5), atol=0.02)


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
