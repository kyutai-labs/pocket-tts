"""Tests for the text splitting logic in split_into_best_sentences."""

import pytest

from pocket_tts.models.tts_model import prepare_text_prompt, split_into_best_sentences
from pocket_tts.modules.text_conditioner import Tokenizer, get_default_tokenizer
from pocket_tts.utils.config import CONFIGS_DIR, load_config


@pytest.fixture(scope="session")
def tokenizer() -> Tokenizer:
    return get_default_tokenizer()


def test_short_text_single_chunk(tokenizer: Tokenizer):
    """Short text should produce a single chunk."""
    chunks = split_into_best_sentences(
        tokenizer,
        "Hello world.",
        50,
        pad_with_spaces_for_short_inputs=False,
        remove_semicolons=False,
    )
    assert len(chunks) == 1


def test_multiple_sentences_split(tokenizer: Tokenizer):
    """Multiple sentences should be split when they exceed max_tokens."""
    text = "First sentence here. Second sentence here. Third sentence here. Fourth sentence here."
    chunks = split_into_best_sentences(
        tokenizer, text, 10, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) > 1


def test_long_sentence_with_commas_is_split(tokenizer: Tokenizer):
    """A long sentence with only commas (no periods) should be split on commas."""
    # This is the core bug from issue #38 - the Tale of Two Cities example
    text = (
        "It was the best of times, it was the worst of times, "
        "it was the age of wisdom, it was the age of foolishness, "
        "it was the epoch of belief, it was the epoch of incredulity, "
        "it was the season of Light, it was the season of Darkness, "
        "it was the spring of hope, it was the winter of despair"
    )
    chunks = split_into_best_sentences(
        tokenizer, text, 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) > 1, "Long comma-separated text should be split into multiple chunks"

    # Verify all content is preserved (no words should be lost in splitting)
    rejoined = " ".join(chunks).lower()
    for phrase in ["best of times", "worst of times", "age of foolishness", "winter of despair"]:
        assert phrase in rejoined, f"'{phrase}' should be preserved after splitting"


def test_long_sentence_with_commas_respects_max_tokens(tokenizer: Tokenizer):
    """Each chunk from comma splitting should respect max_tokens (when possible)."""
    text = (
        "It was the best of times, it was the worst of times, "
        "it was the age of wisdom, it was the age of foolishness, "
        "it was the epoch of belief, it was the epoch of incredulity"
    )
    max_tokens = 20
    chunks = split_into_best_sentences(
        tokenizer, text, max_tokens, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    for chunk in chunks:
        token_count = len(tokenizer(chunk.strip())[0].tolist())
        # Allow some tolerance since comma clauses may vary in size
        assert token_count <= max_tokens * 2, (
            f"Chunk '{chunk[:50]}...' has {token_count} tokens, expected ~{max_tokens}"
        )


def test_mixed_sentences_and_commas(tokenizer: Tokenizer):
    """Text with both sentence boundaries and long comma-separated clauses."""
    text = (
        "Short sentence. "
        "This is a very long sentence with many clauses, separated by commas, "
        "that goes on and on, and on some more, without any periods at all, "
        "until it finally reaches a period. "
        "Another short one."
    )
    chunks = split_into_best_sentences(
        tokenizer, text, 20, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) >= 3


def test_no_commas_no_periods_stays_single_chunk(tokenizer: Tokenizer):
    """Text with no splitting characters stays as a single chunk."""
    text = "one two three four five six seven eight nine ten eleven twelve"
    chunks = split_into_best_sentences(
        tokenizer, text, 5, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    # Should be 1 chunk since there are no split points
    assert len(chunks) == 1


def test_semicolons_and_colons_also_split(tokenizer: Tokenizer):
    """Semicolons and colons should also serve as fallback split points."""
    text = (
        "First clause here; second clause here; third clause here; "
        "fourth clause here; fifth clause here; sixth clause here"
    )
    chunks = split_into_best_sentences(
        tokenizer, text, 15, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) > 1


def test_short_sentence_not_affected_by_comma_splitting(tokenizer: Tokenizer):
    """Sentences under max_tokens should not be affected by comma logic."""
    text = "Hello, world."
    chunks = split_into_best_sentences(
        tokenizer, text, 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) == 1
    assert "hello" in chunks[0].lower()
    assert "world" in chunks[0].lower()


def test_empty_string_raises(tokenizer: Tokenizer):
    """Empty input should raise ValueError from prepare_text_prompt."""
    with pytest.raises(ValueError, match="empty"):
        split_into_best_sentences(
            tokenizer, "", 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
        )


def test_terminal_punctuation_can_be_disabled_for_punctuation_free_training():
    text, _ = prepare_text_prompt(
        "नमस्ते आज आपका दिन कैसा रहा",
        pad_with_spaces_for_short_inputs=False,
        remove_semicolons=False,
        append_terminal_punctuation=False,
    )
    assert text == "नमस्ते आज आपका दिन कैसा रहा"


def test_decimals_are_not_split_on_period(tokenizer: Tokenizer):
    """Decimal periods must not be treated as sentence boundaries (issue #162)."""
    text = (
        "The average human body temperature is 98.6°F, which is a common decimal used in medicine."
    )
    chunks = split_into_best_sentences(
        tokenizer, text, 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) == 1
    assert "98.6" in chunks[0]
    assert "98. 6" not in chunks[0]


def test_multiple_decimals_in_one_sentence(tokenizer: Tokenizer):
    """Several decimals in one sentence should stay intact."""
    text = "Pi is 3.14 and e is 2.718."
    chunks = split_into_best_sentences(
        tokenizer, text, 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) == 1
    assert "3.14" in chunks[0]
    assert "2.718" in chunks[0]
    assert "3. 14" not in chunks[0]
    assert "2. 718" not in chunks[0]


def test_decimal_followed_by_sentence_boundary(tokenizer: Tokenizer):
    """Decimals should be preserved while real sentence boundaries still split."""
    text = (
        "The average human body temperature is 98.6°F, "
        "which is a common decimal used in medicine. "
        "Pi is 3.14 and e is 2.718."
    )
    chunks = split_into_best_sentences(
        tokenizer, text, 20, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) >= 2
    rejoined = " ".join(chunks)
    assert "98.6" in rejoined
    assert "3.14" in rejoined
    assert "2.718" in rejoined
    assert "98. 6" not in rejoined
    assert "3. 14" not in rejoined


def test_sentence_period_after_decimal_still_splits(tokenizer: Tokenizer):
    """A period ending a sentence after a decimal is still a boundary."""
    text = "Version 2.0 is out. Pi is 3.14."
    chunks = split_into_best_sentences(
        tokenizer, text, 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) == 1
    assert "2.0" in chunks[0]
    assert "3.14" in chunks[0]
    assert "2. 0" not in chunks[0]


def test_sentence_ending_in_number_before_number_still_splits(tokenizer: Tokenizer):
    """A period followed by a space is a sentence end, even between two numbers."""
    text = "I counted to 3. 14 people were there."
    chunks = split_into_best_sentences(
        tokenizer, text, 10, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert chunks == ["I counted to 3.", "14 people were there."]


def test_decimal_check_decodes_only_tokens_near_each_period(
    tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch
):
    """Checking each period for a decimal must not decode the whole text around it,
    which made splitting quadratic in the text length."""
    text = "Pi is 3.14 and the sky is blue. " * 200
    decoded_lengths = []
    decode = tokenizer.decode

    def counting_decode(tokens: list[int]) -> str:
        decoded_lengths.append(len(tokens))
        return decode(tokens)

    monkeypatch.setattr(tokenizer, "decode", counting_decode)
    chunks = split_into_best_sentences(
        tokenizer, text, 50, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert "3.14" in chunks[0]
    assert sum(decoded_lengths) < 3 * len(tokenizer(text)[0])


def test_oversized_clause_without_commas_still_returns(tokenizer: Tokenizer):
    """A long clause with no split points should still be returned (not dropped)."""
    # 20 words with no punctuation at all - no way to split
    text = " ".join(f"word{i}" for i in range(20))
    chunks = split_into_best_sentences(
        tokenizer, text, 5, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert len(chunks) == 1
    # prepare_text_prompt capitalizes the first char and adds a trailing period,
    # so compare case-insensitively and strip punctuation
    assert chunks[0].lower().rstrip(".") == text.lower()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hello world", "Hello world."),
        ("it costs 42", "It costs 42."),
        ("hello world!", "Hello world!"),
        ("wait for it...", "Wait for it..."),
        ("hello world,", "Hello world."),
        ("hello world:", "Hello world."),
        ("hello world -", "Hello world."),
        ('he said "go home"', 'He said "go home".'),
        ("she whispered 'run'", "She whispered 'run'."),
        ('he said "go home."', 'He said "go home."'),
        ('he said "go home,"', 'He said "go home."'),
        ("is it (really)?", "Is it (really)?"),
        ("see the note (below)", "See the note (below)."),
        ("up by 50%", "Up by 50%."),
        ("we left at 5 p.m.,", "We left at 5 p.m."),
        ("“really?”,", "“Really?”"),
        ("(pens, etc.),", "(Pens, etc.)"),
    ],
)
def test_terminal_punctuation_is_added_when_missing(text: str, expected: str):
    got, _ = prepare_text_prompt(
        text, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )
    assert got == expected


def test_capitalization_can_be_switched_off():
    """A model whose text is phonemes, not spelling, must not be capitalized.

    Capitalizing rewrites the first sound of the first word. In a romanized
    phoneme alphabet the capital is usually absent from the vocabulary, so the
    opening word becomes the unknown token and is not spoken at all; and where a
    capital *is* a phoneme it changes the sound silently rather than erroring.
    Both were observed in a Persian model whose alphabet uses "S" for sh: "salAm"
    was capitalized to "SalAm" and came out as /shalaam/.
    """
    on, _ = prepare_text_prompt("salAm hAle SomA", False, False)
    assert on.startswith("SalAm")

    off, _ = prepare_text_prompt("salAm hAle SomA", False, False, capitalize_first_letter=False)
    assert off.startswith("salAm")

    # The default is unchanged, so nothing moves for the shipped languages.
    default, _ = prepare_text_prompt("hello there", False, False)
    assert default == "Hello there."


@pytest.mark.parametrize(
    "text, expected",
    [
        ('"hello there," she said.', '"Hello there," she said.'),
        ("“hello there,” she said.", "“Hello there,” she said."),
        ("(quietly) she left.", "(Quietly) she left."),
        ("'tis the season.", "'Tis the season."),
        ('"42 is the answer."', '"42 is the answer."'),
        ('"Already capitalized."', '"Already capitalized."'),
    ],
)
def test_first_letter_after_opening_quotes_is_capitalized(text: str, expected: str):
    got, _ = prepare_text_prompt(text, False, False)
    assert got == expected


def test_replace_characters_rewrites_unseen_characters_before_capitalizing():
    """Characters a model never saw in training are rewritten, and the text is re-tidied."""
    drop = {c: "" for c in '"¡¿«»'}

    got, _ = prepare_text_prompt(
        '"¡Venid a mí, hombres!" Alzó la voz.', False, False, replace_characters=drop
    )
    assert got == "Venid a mí, hombres! Alzó la voz."

    got, _ = prepare_text_prompt(
        "il a dit « l’homme »", False, False, replace_characters={**drop, "’": "'"}
    )
    assert got == "Il a dit l'homme."

    got, _ = prepare_text_prompt('"Vieni stasera?", chiese.', False, False, replace_characters=drop)
    assert got == "Vieni stasera? chiese."

    with pytest.raises(ValueError):
        prepare_text_prompt('"  "', False, False, replace_characters=drop)

    # Empty by default: shipped configs that don't set it are unchanged.
    got, _ = prepare_text_prompt('"Yes," she said.', False, False)
    assert got == '"Yes," she said.'


def _split(tokenizer: Tokenizer, text: str, max_tokens: int) -> list[str]:
    return split_into_best_sentences(
        tokenizer, text, max_tokens, pad_with_spaces_for_short_inputs=False, remove_semicolons=False
    )


REIMBURSEMENT = (
    "The decision will be processed by the S C H E L L I N G department and the result "
    "will be a reimbursement of $822.95, which should be reflected in your account within "
    "a few business days."
)
DECIMAL_COMMA = (
    "Le dossier a été transmis au service comptable de la région et le remboursement prévu "
    "sera de 822,95 €, ce qui devrait apparaître sur votre compte dans quelques jours."
)
SERVICE_FEE = (
    "Sure, I can walk you through the procedure, the solution we typically offer includes "
    "an onsite technician visit, and the standard service fee is $286.50, our team "
    "coordinates with the IRM and CPAM divisions to ensure compliance."
)


@pytest.mark.parametrize(
    "text, max_tokens, number",
    [
        (REIMBURSEMENT, 50, "$822.95,"),
        (SERVICE_FEE, 50, "$286.50,"),
        (DECIMAL_COMMA, 50, "822,95 €,"),
        (
            "The value is 3.14. The next value is larger. And the third one is the largest.",
            10,
            "3.14.",
        ),
    ],
)
def test_no_chunk_ends_on_a_decimal_number(
    tokenizer: Tokenizer, text: str, max_tokens: int, number: str
):
    """A chunk ending on "$822.95," would get a terminal period appended, and the model then takes
    the decimal point for the sentence end and drops the decimals: keep it with what follows."""
    chunks = _split(tokenizer, text, max_tokens)
    assert any(number in chunk and not chunk.endswith(number) for chunk in chunks), chunks
    assert " ".join(chunks).split() == text.split()


@pytest.mark.parametrize(
    "text",
    [
        "A coffee costs $3.50. A tea costs $2.80. A slice of cake costs $4.25. A sandwich costs "
        "$6.90. A bottle of water costs $1.75. A salad costs $7.20. Thank you for your visit.",
        "The lap times were 58.21, 57.94, 58.03, 57.88, 58.40, 59.12, 58.77, 58.65, 58.31, 57.99, "
        "and 57.75, which was the best of the day.",
    ],
)
def test_consecutive_decimal_numbers_do_not_exceed_max_tokens(tokenizer: Tokenizer, text: str):
    """When every sentence or clause ends on a decimal number, keeping each one with the next must
    not turn the whole text into one chunk: the model stops before the end of it."""
    chunks = _split(tokenizer, text, 50)
    assert len(chunks) > 1
    assert all(len(tokenizer.encode(chunk)) <= 50 for chunk in chunks), chunks
    assert " ".join(chunks).split() == text.split()


def test_splits_without_decimal_numbers_are_unchanged(tokenizer: Tokenizer):
    assert _split(tokenizer, "First sentence here. Second sentence here. Third one.", 10) == [
        "First sentence here.",
        "Second sentence here.",
        "Third one.",
    ]
    text = (
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the "
        "age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was "
        "the season of Light, it was the season of Darkness"
    )
    assert _split(tokenizer, text, 20) == [
        "It was the best of times, it was the worst of times,",
        "it was the age of wisdom, it was the age of foolishness,",
        "it was the epoch of belief,",
        "it was the epoch of incredulity,",
        "it was the season of Light, it was the season of Darkness.",
    ]
    # Integers and sentence-final years are not decimal numbers.
    assert _split(tokenizer, "We met in 2008. It was raining. The bus was late.", 8) == [
        "We met in 2008.",
        "It was raining.",
        "The bus was late.",
    ]


def test_commas_between_digits_do_not_split(tokenizer: Tokenizer):
    """Splitting a long sentence on commas must not cut "1,994.42" or "3,5" (decimal comma)."""
    text = (
        "The technician reported that the centrifuge needs 1,994.42 kW and an extra 1,874 kW to "
        "function on 06-30-2028 at 14 Lab Court, E8 5TT Manchester, MU9S 3VC, le taux est de 3,5 %"
    )
    chunks = _split(tokenizer, text, 20)
    assert len(chunks) > 1
    for number in ["1,994.42", "1,874", "3,5"]:
        assert any(number in chunk for chunk in chunks), (number, chunks)


URLS = (
    "You can view the details of your consultation and of the invoice at www.actu.com/tech, "
    "or send an email to liam_jones@icloud.com, and we will reply before 4 p.m. on Monday."
)
TITLES = (
    "Hi, I'm calling to follow up on your latest lab results, the ones we discussed with Dr. "
    "Miller and Prof. Chen, the specialists in cardiology, and the general practitioner."
)


@pytest.mark.parametrize(
    "text, kept",
    [
        (URLS, ["www.actu.com/tech,", "liam_jones@icloud.com,", "p.m."]),
        (TITLES, ["Dr. Miller", "Prof. Chen"]),
    ],
)
def test_no_cut_inside_words_or_after_titles(tokenizer: Tokenizer, text: str, kept: list[str]):
    """A period followed by a letter (URLs, emails, "p.m.") or ending a title ("Dr.") is not a
    sentence end: no chunk is cut there and no space is inserted ("icloud. com")."""
    chunks = _split(tokenizer, text, 20)
    assert len(chunks) > 1
    for words in kept:
        assert any(words in chunk for chunk in chunks), (words, chunks)
    assert " ".join(chunks).split() == text.split()


def test_sentence_ending_on_an_abbreviation_still_splits(tokenizer: Tokenizer):
    assert _split(tokenizer, "We live in the U.S. It is big. Very big.", 8) == [
        "We live in the U.S.",
        "It is big. Very big.",
    ]


@pytest.mark.parametrize(
    "text, kept",
    [
        ("Cinq ans plus tard seulement, M. Bovary connut la vérité, et il l'accepta.", "M. Bovary"),
        ("Yo le aseguro al Sr. Rey que no hay otra casa como esta, ni la habrá.", "Sr. Rey"),
        ("Nel pomeriggio il dott. Bianchi parlò a lungo, poi tornò a casa.", "dott. Bianchi"),
        ("Gisteren middag sprak dhr. Jansen met de buren, en toen ging hij weg.", "dhr. Jansen"),
    ],
)
def test_titles_of_other_languages_stay_with_their_name(tokenizer: Tokenizer, text: str, kept: str):
    chunks = _split(tokenizer, text, 20)
    assert len(chunks) > 1
    assert any(kept in chunk for chunk in chunks), chunks


@pytest.mark.parametrize(
    "text, max_tokens, expected",
    [
        ("He said “Stop.”", 50, ["He said “Stop.”"]),
        ("He said “Stop.” Then he left.", 8, ["He said “Stop.”", "Then he left."]),
        (
            "A long first sentence goes right here. He said “Stop.”",
            9,
            ["A long first sentence goes right here.", "He said “Stop.”"],
        ),
        ("He said 'Stop.' Then he left.", 8, ["He said 'Stop.'", "Then he left."]),
        # The tokenizer merges '."', '!"' and '?"' into one token.
        ('He said "Stop." Then he left.', 8, ['He said "Stop."', "Then he left."]),
        ('"Run!" "Why?" "Now."', 4, ['"Run!"', '"Why?"', '"Now."']),
        ("(quietly.) Okay then.", 4, ["(Quietly.)", "Okay then."]),
        ("He said (“Stop.”) Then he left.", 8, ["He said (“Stop.”)", "Then he left."]),
        (
            "“Stop,” he said, and then he left the room very quietly.",
            8,
            ["“Stop,”", "he said,", "and then he left the room very quietly."],
        ),
    ],
)
def test_closing_quotes_and_brackets_stay_with_their_sentence(
    tokenizer: Tokenizer, text: str, max_tokens: int, expected: list[str]
):
    """A closer right after the punctuation ends that sentence or clause: it must not start the
    next chunk, become a chunk of its own, or get a space inserted before it ("Stop. ”")."""
    assert _split(tokenizer, text, max_tokens) == expected


def test_opening_quote_of_the_next_sentence_is_not_moved(tokenizer: Tokenizer):
    assert _split(tokenizer, "He left. “Hi.” Bye.", 4) == ["He left.", "“Hi.”", "Bye."]


DROP_QUOTES = {c: "" for c in '"“”'}


@pytest.mark.parametrize(
    "text, replace_characters, expected",
    [
        ("At 5 p.m., we left.", {"’": "'"}, "At 5 p.m., we left."),
        ("Acme Inc.; Foo Inc.: both.", {"’": "'"}, "Acme Inc.; Foo Inc.: both."),
        # Only the comma left behind by the deleted quote is stray.
        ("“We left at 5 p.m., sir.”, he said.", DROP_QUOTES, "We left at 5 p.m., sir. he said."),
        ("“It is done.”, he said.", DROP_QUOTES, "It is done. he said."),
        ("It is done. — He left.", {"—": ","}, "It is done. He left."),
        # As with "...", the comma written after an ellipsis is kept.
        ("He waited…, then left.", {"…": "..."}, "He waited..., then left."),
        ("“He waited…”, he said.", {**DROP_QUOTES, "…": "..."}, "He waited... he said."),
    ],
)
def test_replace_characters_only_drops_stray_commas(
    text: str, replace_characters: dict[str, str], expected: str
):
    got, _ = prepare_text_prompt(text, False, False, replace_characters=replace_characters)
    assert got == expected


@pytest.mark.parametrize("replace_characters", [None, {"’": "'"}])
@pytest.mark.parametrize(
    "text, max_tokens, expected",
    [
        (
            "Read this. The meeting starts at 5 p.m., and everyone is expected to be there on time.",
            26,
            [
                "Read this.",
                "The meeting starts at 5 p.m., and everyone is expected to be there on time.",
            ],
        ),
        (
            "Read this. She works for Acme Inc., which makes very small rockets.",
            18,
            ["Read this.", "She works for Acme Inc., which makes very small rockets."],
        ),
        (
            "Read this. He asked “Really?”, and left the room without a word.",
            21,
            ["Read this.", "He asked “Really?”, and left the room without a word."],
        ),
        # Over the limit, the sentence is still split on its commas, this one included.
        (
            "The meeting starts at 5 p.m., and everyone is expected to be there on time.",
            16,
            ["The meeting starts at 5 p.m.,", "and everyone is expected to be there on time."],
        ),
        # Without the comma, the abbreviation can end the sentence.
        (
            "The meeting ends at 5 p.m. Everyone goes home.",
            16,
            ["The meeting ends at 5 p.m.", "Everyone goes home."],
        ),
    ],
)
def test_mark_followed_by_a_comma_does_not_end_the_sentence(
    tokenizer: Tokenizer,
    text: str,
    max_tokens: int,
    expected: list[str],
    replace_characters: dict[str, str] | None,
):
    """In "5 p.m., and" or "“Really?”, and" the sentence goes on: no cut before or at the comma."""
    chunks = split_into_best_sentences(
        tokenizer, text, max_tokens, False, False, replace_characters=replace_characters
    )
    assert chunks == expected


@pytest.mark.parametrize(
    "text",
    [
        "The shop sells many things (pens, paper, folders, etc.), and most of them are cheap.",
        "He waited for an answer..., but nobody in the crowded room said a single word to him.",
        "The doors open at 5:30 p.m.: bring your ticket, your badge, etc.; we close at 9 p.m.",
    ],
)
def test_chunks_cut_after_a_kept_comma_join_back_to_the_prepared_text(
    tokenizer: Tokenizer, text: str
):
    """Teacher forcing prepares the previous chunk and the new one again, joined by a space."""
    replace_characters = {"’": "'"}
    whole, _ = prepare_text_prompt(text, False, False, replace_characters=replace_characters)
    chunks = split_into_best_sentences(
        tokenizer, text, 14, False, False, replace_characters=replace_characters
    )
    assert len(chunks) > 1
    joined, _ = prepare_text_prompt(
        " ".join(chunks), False, False, replace_characters=replace_characters
    )
    assert joined == whole == text


@pytest.mark.parametrize("language", sorted(path.stem for path in CONFIGS_DIR.glob("*.yaml")))
def test_unicode_ellipsis_ends_a_sentence(tokenizer: Tokenizer, language: str):
    """A single "…" character splits a long text like three periods do."""
    config = load_config(CONFIGS_DIR / f"{language}.yaml")
    dots = "Nobody came... The street was empty... Then a door closed... It was late..."
    expected = ["Nobody came... The street was empty...", "Then a door closed... It was late..."]
    for text in (dots, dots.replace("...", "…")):
        chunks = split_into_best_sentences(
            tokenizer, text, 14, False, False, replace_characters=config.replace_characters
        )
        assert [" ".join(chunk.split()) for chunk in chunks] == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("… Then he left the room.", ["... Then he left the room."]),
        ("He left the room. … Nobody spoke.", ["He left the room.", "... Nobody spoke."]),
        (
            "She left the room. “…and then he stopped.” Nobody spoke.",
            ["She left the room.", '"...and then he stopped."', "Nobody spoke."],
        ),
        ("He waited…, then he left the room.", ["He waited...,", "then he left the room."]),
    ],
)
def test_ellipsis_that_opens_a_sentence_stays_with_it(
    tokenizer: Tokenizer, text: str, expected: list[str]
):
    chunks = split_into_best_sentences(
        tokenizer, text, 8, False, False, replace_characters={"…": "...", "“": '"', "”": '"'}
    )
    assert [" ".join(chunk.split()) for chunk in chunks] == expected
