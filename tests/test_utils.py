from pathlib import Path

import pytest

from pocket_tts.utils import utils


def test_download_http_cache_suffix_ignores_query_string(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    class Response:
        content = b"data"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(utils, "make_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(utils.requests, "get", lambda url, **kwargs: Response())

    cached_file = utils.download_if_necessary("https://example.com/audio.wav?download=true")

    assert cached_file.parent == tmp_path
    assert cached_file.suffix == ".wav"
    assert "?" not in cached_file.name
    assert cached_file.read_bytes() == b"data"


def test_interrupted_download_does_not_poison_the_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A download that fails while being written must not leave a truncated
    file behind: the next call would return it instead of downloading again."""

    class Response:
        content = b"complete audio data"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(utils, "make_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(utils.requests, "get", lambda url, **kwargs: Response())

    real_open = open

    def failing_open(path, mode="r", *args, **kwargs):
        file = real_open(path, mode, *args, **kwargs)
        if "wb" not in mode:
            return file

        class FailingWriter:
            def write(self, data):
                file.write(data[:5])
                raise OSError("interrupted")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                file.close()

        return FailingWriter()

    monkeypatch.setattr("builtins.open", failing_open)
    with pytest.raises(OSError, match="interrupted"):
        utils.download_if_necessary("https://example.com/voice.wav")
    assert list(tmp_path.iterdir()) == []

    monkeypatch.undo()
    monkeypatch.setattr(utils, "make_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(utils.requests, "get", lambda url, **kwargs: Response())
    cached_file = utils.download_if_necessary("https://example.com/voice.wav")
    assert cached_file.read_bytes() == b"complete audio data"


@pytest.mark.parametrize(
    "config_path", sorted((Path(__file__).parent.parent / "pocket_tts" / "config").glob("*.yaml"))
)
def test_shipped_configs_sample_at_the_tuned_temperature(config_path: Path):
    # Configs without an explicit value used to fall back to 0.7 silently (#322).
    from pocket_tts.utils.config import load_config

    assert load_config(config_path).default_temperature == 0.3


def test_eos_threshold_defaults_to_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """load_model takes the EOS threshold from the config unless the caller passes one."""
    import yaml

    from pocket_tts import TTSModel
    from pocket_tts.default_parameters import DEFAULT_EOS_THRESHOLD

    config = Path(__file__).parent.parent / "pocket_tts" / "config" / "english.yaml"
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        yaml.safe_dump({**yaml.safe_load(config.read_text()), "default_eos_threshold": -1.0})
    )
    seen = []
    monkeypatch.setattr(
        TTSModel,
        "_from_pydantic_config_with_weights",
        classmethod(lambda cls, cfg, temp, steps, clamp, eos, origin: seen.append(eos)),
    )
    TTSModel.load_model(config=config)
    TTSModel.load_model(config=custom)
    TTSModel.load_model(config=custom, eos_threshold=-2.0)
    assert seen == [DEFAULT_EOS_THRESHOLD, -1.0, -2.0]
