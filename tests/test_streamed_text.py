"""Tests for generating speech from a text that arrives in pieces, as from stdin or an LLM."""

import io
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import cast

import pytest
import torch
from typer.testing import CliRunner

from pocket_tts import TTSModel
from pocket_tts.data.audio import audio_read
from pocket_tts.main import cli_app
from pocket_tts.models.text_chunking import (
    split_into_best_sentences,
    split_text_stream_into_best_sentences,
)
from pocket_tts.modules.text_conditioner import Tokenizer, get_default_tokenizer

runner = CliRunner()


@pytest.fixture(scope="session")
def tokenizer() -> Tokenizer:
    return get_default_tokenizer()


def chunks_with_pieces_read(
    tokenizer: Tokenizer, pieces: Iterable[str], max_tokens: int = 50
) -> list[tuple[int, str]]:
    """Return each chunk of the stream with the number of pieces read when it was yielded."""
    pieces_read: list[str] = []

    def text_stream() -> Iterator[str]:
        for piece in pieces:
            pieces_read.append(piece)
            yield piece

    chunks = split_text_stream_into_best_sentences(
        tokenizer,
        text_stream(),
        max_tokens,
        pad_with_spaces_for_short_inputs=False,
        remove_semicolons=False,
    )
    return [(len(pieces_read), chunk) for chunk in chunks]


def test_a_text_in_one_piece_is_chunked_like_the_whole_text(tokenizer: Tokenizer):
    text = (
        "The first sentence is here. Dr. Miller paid $3.5 for it. "
        "Then he left, saying “goodbye.” A long sentence follows, with many words in it, so "
        "that the text needs more than one chunk of ten tokens.\n"
    )

    streamed = [chunk for _, chunk in chunks_with_pieces_read(tokenizer, [text], 10)]

    assert streamed == split_into_best_sentences(
        tokenizer, text, 10, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(streamed) > 1


def test_each_sentence_is_yielded_once_the_next_one_starts(tokenizer: Tokenizer):
    words = ["Hello ", "there. ", "How ", "are ", "you? ", "Fine, ", "thanks."]

    assert chunks_with_pieces_read(tokenizer, words) == [
        (3, "Hello there."),
        (6, "How are you?"),
        (7, "Fine, thanks."),
    ]


def test_pieces_can_cut_words_and_punctuation(tokenizer: Tokenizer):
    pieces = ["Hel", "lo the", "re", ".", " Ho", "w are you", "?"]

    assert chunks_with_pieces_read(tokenizer, pieces) == [(5, "Hello there."), (7, "How are you?")]


def test_titles_and_decimals_do_not_end_a_streamed_sentence(tokenizer: Tokenizer):
    words = "Dr. Miller paid $3.5. Then he left. He was happy.".split(" ")
    pieces = [word + " " for word in words]

    assert chunks_with_pieces_read(tokenizer, pieces) == [
        (8, "Dr. Miller paid $3.5. Then he left."),
        (10, "He was happy."),
    ]


def test_a_line_break_ends_the_text_received_so_far(tokenizer: Tokenizer):
    pieces = ["a line without punctuation\n", "and another ", "one\n", "the end"]

    assert chunks_with_pieces_read(tokenizer, pieces) == [
        (1, "A line without punctuation."),
        (3, "And another one."),
        (4, "The end."),
    ]


def test_a_blank_stream_yields_no_chunk(tokenizer: Tokenizer):
    assert chunks_with_pieces_read(tokenizer, ["", " ", "\n", "\t"]) == []


@pytest.mark.parametrize("teacher_force_previous_chunk", [False, True])
def test_generate_audio_stream_starts_before_the_text_stream_ends(
    monkeypatch: pytest.MonkeyPatch, teacher_force_previous_chunk: bool
):
    model = TTSModel.load_model()
    voice_state = model.get_state_for_audio_prompt("alba")
    generated_texts: list[str] = []
    conditioner = model.flow_lm.conditioner
    prepare = conditioner.prepare

    def record_text(text: str) -> torch.Tensor:
        generated_texts.append(text.strip())
        return prepare(text)

    monkeypatch.setattr(conditioner, "prepare", record_text)
    pieces_read: list[str] = []

    def text_stream() -> Iterator[str]:
        for piece in ["This is the first sentence. ", "And this is ", "the second one."]:
            pieces_read.append(piece)
            yield piece

    stream = model.generate_audio_stream(
        voice_state, text_stream(), teacher_force_previous_chunk=teacher_force_previous_chunk
    )
    next(stream)
    # The first sentence was generated once the second one started, not at the end of the text.
    assert len(pieces_read) == 2
    assert generated_texts == ["This is the first sentence."]

    assert sum(chunk.shape[-1] for chunk in stream) > 0
    second_text = "And this is the second one."
    if teacher_force_previous_chunk:
        second_text = f"This is the first sentence. {second_text}"
    assert generated_texts == ["This is the first sentence.", second_text]


def test_generate_reads_text_from_stdin(tmp_path: Path):
    output_file = tmp_path / "stdin_output.wav"

    result = runner.invoke(
        cli_app,
        ["generate", "--text", "-", "--output-path", str(output_file)],
        input="Hello world. This text comes from stdin.\n",
    )

    assert result.exit_code == 0
    audio, sample_rate = audio_read(str(output_file))
    assert sample_rate == 24000
    assert audio.shape[1] > 24000


def test_generate_with_an_empty_stdin_fails_without_creating_the_output(tmp_path: Path):
    output_file = tmp_path / "empty_stdin_output.wav"

    result = runner.invoke(
        cli_app, ["generate", "--text", "-", "--output-path", str(output_file)], input=" \n"
    )

    assert result.exit_code == 1
    assert not output_file.exists()


def test_generate_speaks_stdin_while_it_is_still_open():
    """`some-llm | pocket-tts generate --text - --output-path - | aplay` speaks as the text comes."""
    process = subprocess.Popen(
        [sys.executable, "-m", "pocket_tts", "generate", "-q", "--text", "-", "--output-path", "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    stdout = cast(io.BufferedReader, process.stdout)
    received: queue.Queue[bytes] = queue.Queue()

    def read_stdout() -> None:
        while data := stdout.read1(1 << 16):
            received.put(data)
        received.put(b"")

    threading.Thread(target=read_stdout, daemon=True).start()
    try:
        process.stdin.write(b"This is the first sentence, written before the others.\n")
        process.stdin.flush()
        audio = b""
        deadline = time.monotonic() + 120
        # The header, then at least half a second of 16-bit audio at 24 kHz.
        while len(audio) < 44 + 24000 and time.monotonic() < deadline:
            try:
                audio += received.get(timeout=1)
            except queue.Empty:
                continue
        assert len(audio) >= 44 + 24000, "no audio while stdin was still open"
        audio_before_the_end = len(audio)

        process.stdin.write(b"And this one comes later.\n")
        process.stdin.close()
        while data := received.get(timeout=120):
            audio += data
        assert process.wait(timeout=30) == 0
    finally:
        process.kill()

    assert audio[:4] == b"RIFF"
    assert len(audio) > audio_before_the_end + 24000
