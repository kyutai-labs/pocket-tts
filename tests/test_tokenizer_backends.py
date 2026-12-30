"""The tokenizer.json backend must reproduce the SentencePiece ids exactly."""

from pathlib import Path

import pytest

from pocket_tts.modules.text_conditioner import (
    DEFAULT_TOKENIZER_N_BINS,
    JsonTokenizer,
    SentencePieceTokenizer,
    build_tokenizer,
    encoder_from_serialized,
)

SP_PATH = (
    "hf://kyutai/pocket-tts-without-voice-cloning/"
    "tokenizer.model@d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3"
)
JSON_PATH = (
    "hf://kyutai/pocket-tts-without-voice-cloning/"
    "tokenizer.json@00eac05ed3d16bdc3f6b5d598874019c34a89214"
)
# Leading and repeated whitespace exercise SentencePiece's add_dummy_prefix, the
# one place the two implementations can disagree.
TEXTS = [
    "Hello, world!",
    "café",
    " Hello, world!",
    "  hello  ",
    " ",
    "",
    "14½-13½",
    "Donkey kong uses the front lever to dodge the smash attack from fox.",
]


@pytest.mark.parametrize("text", TEXTS)
def test_json_matches_sentencepiece(text: str) -> None:
    sp = SentencePieceTokenizer(DEFAULT_TOKENIZER_N_BINS, SP_PATH)
    js = JsonTokenizer(DEFAULT_TOKENIZER_N_BINS, JSON_PATH)
    assert js.encode(text) == sp.encode(text)
    assert js.decode(js.encode(text)) == sp.decode(sp.encode(text))


def test_build_tokenizer_picks_the_backend() -> None:
    assert isinstance(build_tokenizer(DEFAULT_TOKENIZER_N_BINS, JSON_PATH), JsonTokenizer)
    # A community model trained before this change keeps working.
    assert isinstance(build_tokenizer(DEFAULT_TOKENIZER_N_BINS, SP_PATH), SentencePieceTokenizer)
    assert isinstance(
        build_tokenizer(DEFAULT_TOKENIZER_N_BINS, SP_PATH, "sentencepiece"), SentencePieceTokenizer
    )


@pytest.mark.parametrize("path", [SP_PATH, JSON_PATH])
def test_serialize_round_trips_through_a_worker_payload(path: str) -> None:
    tokenizer = build_tokenizer(DEFAULT_TOKENIZER_N_BINS, path)
    encode = encoder_from_serialized(*tokenizer.serialize())
    for text in TEXTS:
        assert encode(text) == tokenizer.encode(text)


def test_convert_tokenizer_reproduces_sentencepiece() -> None:
    """The shipped tokenizer.json is what training/scripts/convert_tokenizer.py emits."""
    import sentencepiece as spm

    from pocket_tts.utils.utils import download_if_necessary
    from training.scripts.convert_tokenizer import CHECKS, build

    model = download_if_necessary(SP_PATH)
    encode = encoder_from_serialized("tokenizers", build(Path(model)).encode())
    sp = spm.SentencePieceProcessor(model_file=str(model))
    for text in CHECKS + TEXTS:
        assert encode(text) == sp.encode(text, out_type=int), text


@pytest.mark.parametrize("model_type", ["unigram", "bpe"])
def test_convert_tokenizer_reproduces_sentencepiece_defaults(
    tmp_path: Path, model_type: str
) -> None:
    """sentencepiece's own defaults fold characters and spaces, unlike the shipped tokenizers."""
    import sentencepiece as spm

    from training.scripts.convert_tokenizer import CHECKS, build

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(TEXTS * 20), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "tokenizer"),
        vocab_size=320,
        model_type=model_type,
        byte_fallback=True,
        hard_vocab_limit=False,
    )
    model = tmp_path / "tokenizer.model"
    encode = encoder_from_serialized("tokenizers", build(model).encode())
    sp = spm.SentencePieceProcessor(model_file=str(model))
    for text in CHECKS + TEXTS:
        assert encode(text) == sp.encode(text, out_type=int), text
