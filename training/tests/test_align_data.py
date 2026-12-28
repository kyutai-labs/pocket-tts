from pathlib import Path

import numpy as np
import sphn

from training.scripts.align_data import _load_utterance


def test_first_utterance_stops_before_the_rest_of_the_chapter(tmp_path: Path):
    sr = 16000
    path = str(tmp_path / "chapter.wav")
    sphn.write_wav(path, np.zeros(2 * sr, dtype=np.float32), sr)

    wav = _load_utterance({"path": path, "start": 0.0, "duration": 1.0}, sr)

    assert len(wav) == sr


def test_zero_start_without_duration_reads_the_full_file(tmp_path: Path):
    sr = 16000
    path = str(tmp_path / "utterance.wav")
    sphn.write_wav(path, np.zeros(2 * sr, dtype=np.float32), sr)

    wav = _load_utterance({"path": path, "start": 0.0}, sr)

    assert len(wav) == 2 * sr
