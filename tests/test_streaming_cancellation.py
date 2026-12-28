"""Tests that cancelling a stream stops the generation."""

import threading
import time
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any, ParamSpec, TypeVar, cast

import pytest
import torch

import pocket_tts.main
from pocket_tts import TTSModel
from pocket_tts.models.tts_model import LatentQueue, ResultQueue

# A single sentence, short enough to stay in one chunk but long enough that its
# generation is still running when we cancel it.
TEXT = "This sentence takes a while to generate, which leaves time to cancel it early."

P = ParamSpec("P")
R = TypeVar("R")


def _record_calling_thread(record: list[threading.Thread], fn: Callable[P, R]) -> Callable[P, R]:
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        record.append(threading.current_thread())
        return fn(*args, **kwargs)

    return wrapper


def count_generation_steps(
    model: TTSModel, monkeypatch: pytest.MonkeyPatch
) -> list[threading.Thread]:
    """Make the model record the thread of each generation step in the returned list."""
    generation_steps: list[threading.Thread] = []
    monkeypatch.setattr(
        model,
        "_run_flow_lm_and_increment_step",
        _record_calling_thread(generation_steps, model._run_flow_lm_and_increment_step),
    )
    return generation_steps


def test_setting_the_stop_event_stops_the_generation(monkeypatch: pytest.MonkeyPatch):
    model = TTSModel.load_model()
    voice_state = model.get_state_for_audio_prompt("alba")
    generation_steps = count_generation_steps(model, monkeypatch)

    stop = threading.Event()
    stream = model.generate_audio_stream(voice_state, TEXT, stop=stop)
    next(stream)
    stop.set()
    steps_when_stopped = len(generation_steps)
    for _ in stream:  # the stream ends early instead of generating the whole sentence
        pass

    # At most the step that was already running when the event was set finished.
    assert len(generation_steps) <= steps_when_stopped + 1


def test_client_disconnect_stops_the_generation(monkeypatch: pytest.MonkeyPatch):
    model = TTSModel.load_model()
    monkeypatch.setattr(pocket_tts.main, "tts_model", model)
    voice_state = model.get_state_for_audio_prompt("alba")
    generation_steps = count_generation_steps(model, monkeypatch)

    stream = pocket_tts.main.generate_data_with_state(TEXT, voice_state)
    next(stream)
    # This is what the server does with the response when the client disconnects.
    stream.close()
    request_threads = set(generation_steps)
    steps_when_disconnected = len(generation_steps)

    # The next request has the model to itself: while it generates, the
    # disconnected request's threads never run another step.
    model.generate_audio(voice_state, TEXT)
    leftover_steps = generation_steps[steps_when_disconnected:]
    assert not request_threads & set(leftover_steps)


def test_closing_the_public_stream_stops_the_generation(monkeypatch: pytest.MonkeyPatch):
    """Breaking out of the stream must stop the model instead of generating for nobody."""
    model = TTSModel.load_model()
    voice_state = model.get_state_for_audio_prompt("alba")
    generation_steps = count_generation_steps(model, monkeypatch)

    stream = cast(
        Generator[torch.Tensor, None, None], model.generate_audio_stream(voice_state, TEXT * 2)
    )
    next(stream)
    stream.close()
    steps_at_close = len(generation_steps)
    time.sleep(0.2)

    assert len(generation_steps) == steps_at_close


def test_closing_a_stream_joins_its_worker_threads():
    """Closing the generator sets the stop event and waits for the worker threads."""
    stop = threading.Event()
    worker_done = threading.Event()

    def fake_decode(
        latents_queue: LatentQueue,
        result_queue: ResultQueue,
        mimi_sequence_length: int,
        mimi_steps_per_latent: int,
        warmup_latents: torch.Tensor | None = None,
    ) -> None:
        result_queue.put(("chunk", torch.zeros(1, 1, 8)))
        latents_queue.get()
        result_queue.put(("done", None))
        worker_done.set()

    def fake_generate(**kwargs: object) -> threading.Thread:
        stop_event = cast(threading.Event, kwargs["stop"])
        latents_queue = cast(LatentQueue, kwargs["latents_queue"])

        def run() -> None:
            while not stop_event.is_set():
                time.sleep(0.005)
            latents_queue.put(None)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    model = cast(
        Any,
        SimpleNamespace(
            flow_lm=SimpleNamespace(
                conditioner=SimpleNamespace(prepare=lambda text: torch.zeros(1, 1))
            ),
            mimi=SimpleNamespace(encoder_frame_rate=1, frame_rate=1),
            _DECODER_WARMUP_FRAMES=2,
            config=SimpleNamespace(mimi=SimpleNamespace(sample_rate=10)),
            _estimate_max_gen_len=lambda token_count: 1,
            _decode_audio_worker=fake_decode,
            _generate=fake_generate,
        ),
    )
    stream = cast(
        Generator[torch.Tensor, None, None],
        TTSModel._generate_audio_stream_short_text(
            model,
            model_state={},
            text_to_generate="hi",
            frames_after_eos=1,
            copy_state=False,
            stop=stop,
        ),
    )

    next(stream)
    stream.close()

    assert stop.is_set()
    assert worker_done.is_set()
