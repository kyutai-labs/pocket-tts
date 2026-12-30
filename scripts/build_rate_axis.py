"""Build a speaking-rate axis next to the corresponding model config.

Each input line is a built-in voice name, a tab and a prepared sentence in the model's language.
Use several voices and different sentences for calibration. Choose the layer per model.
"""

import copy
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import torch
import typer
from torch.nn.functional import interpolate

from pocket_tts import TTSModel
from pocket_tts.modules.speaking_rate import RateAxis, clamp
from pocket_tts.modules.stateful_module import ModelState
from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES


def prompts(model: TTSModel, path: Path) -> Iterator[tuple[ModelState, int]]:
    for line in path.read_text().splitlines():
        voice, text = line.split("\t", 1)
        if voice not in _ORIGINS_OF_PREDEFINED_VOICES:
            raise ValueError(f"Unknown built-in voice {voice}")
        state = model.get_state_for_audio_prompt(voice)
        tokens = model.flow_lm.conditioner.prepare(text)
        limit = model._estimate_max_gen_len(tokens.shape[1])
        model._expand_kv_cache(state, model._flow_lm_current_end(state) + tokens.shape[1] + limit)
        model._run_flow_lm_and_increment_step(state, text_tokens=tokens)
        yield state, limit


@torch.no_grad()
def build(fit: Path, calibration: Path, output: Path, language: str = "english", layer: int = 4):
    model = TTSModel.load_model(language=language)
    block = model.flow_lm.transformer.layers[layer]

    def generate(state: ModelState, limit: int) -> torch.Tensor:
        torch.manual_seed(17)
        frames: list[torch.Tensor] = []
        model._autoregressive_generation(
            copy.deepcopy(state), limit, 0, queue.Queue(), threading.Event(), frames
        )
        if len(frames) == limit:
            raise ValueError("Generation did not stop. Reduce the coordinate range.")
        return torch.cat(frames, dim=1)

    # Replay slow, original and fast versions of the same latents after the same prompt.
    outputs: list[list[torch.Tensor]] = [[], [], []]
    for state, limit in prompts(model, fit):
        x = generate(state, limit)
        for group, speed in zip(outputs, (0.65, 1.0, 1.6), strict=True):
            n = round(x.shape[1] / speed)
            y = interpolate(x.mT, n, mode="linear", align_corners=True).mT
            inputs = torch.cat([torch.full_like(y[:, :1], torch.nan), y[:, :-1]], dim=1)
            model._expand_kv_cache(state, model._flow_lm_current_end(state) + n)
            with block.register_forward_hook(lambda m, args, out, g=group: g.append(out[0])):
                model._run_flow_lm_and_increment_step(
                    copy.deepcopy(state), backbone_input_latents=inputs
                )
    slow, normal, fast = (torch.cat(group).mean(0) for group in outputs)
    delta = (fast - slow).norm() / 2
    direction = (fast - slow) / (2 * delta)
    coordinates = normal @ direction + delta * torch.tensor([-5, -4.5, -4, -3, -1.5, 0, 2, 4, 5])

    baseline = 0
    lengths = torch.zeros_like(coordinates)
    for state, limit in prompts(model, calibration):
        baseline += generate(state, limit).shape[1]
        for i, coordinate in enumerate(coordinates):
            with clamp(block, direction, float(coordinate)):
                lengths[i] += generate(state, limit).shape[1]
    speeds = baseline / lengths
    # Stay between measured extrema. A stronger setting can reverse the effect.
    span = slice(int(speeds.argmin()), int(speeds.argmax()) + 1)
    coordinates, speeds = coordinates[span], speeds[span]
    if len(speeds) < 2 or not (speeds.diff() > 0).all() or not speeds[0] < 1 < speeds[-1]:
        raise ValueError(f"Invalid speeds {speeds.tolist()}. Try more data or another layer.")
    RateAxis(layer, direction, coordinates, speeds).save(output)


if __name__ == "__main__":
    typer.run(build)
