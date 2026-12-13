import numpy as np

from fy_asr.codeswitch import (
    Bootstrap,
    Bracket,
    Equivalence,
    Glosses,
    Review,
    Tag,
    Tagger,
    Token,
    error_kind,
    same_utterance,
    tokens,
)
from fy_asr.corpora import Utterance

TAGGER = Tagger(
    frisian=frozenset({"en", "doe", "sei", "hy", "foaruit", "net", "ik"}),
    dutch=frozenset({"en", "toen", "jongen", "kom", "jij", "net", "ik"}),
)


def tok(unit: str, word: str, tag: Tag, wrong: bool = False, item: int = 0) -> Token:
    outcome, hyp = ("sub", "x") if wrong else ("ok", "")
    return Token(unit, unit, item, 0, 0, word, tag, "", outcome, hyp)


def test_tokens_score_each_reference_word_and_split_brackets() -> None:
    switch = Utterance(
        "a.wav", "toen sei hy jongen kom sei", "bhc", "s", 1.0, "r", 0.0, (3, 4, 5)
    )
    overlap = Utterance("b.wav", "foaruit ik net", "bhc", "s", 1.0, "r", 0.0, (0, 1))
    toks = tokens(
        [switch, overlap], ["doe sei jongen kim sei", "foaruit ik net"], TAGGER
    )
    assert [(t.word, t.tag, t.bracket, t.outcome, t.hyp) for t in toks] == [
        ("toen", "nl", "", "sub", "doe"),
        ("sei", "fy", "", "ok", ""),
        ("hy", "fy", "", "del", ""),
        ("jongen", "nl", "switch", "ok", ""),
        ("kom", "nl", "switch", "sub", "kim"),
        ("sei", "fy", "switch", "ok", ""),
        ("foaruit", "fy", "overlap", "ok", ""),
        ("ik", "shared", "overlap", "ok", ""),
        ("net", "shared", "", "ok", ""),
    ]
    assert error_kind(toks[0], TAGGER) == "Frisian-list word"
    assert error_kind(toks[2], TAGGER) == "dropped"
    assert error_kind(toks[4], TAGGER) == "word in neither list"


def test_glosses_find_translations_only_when_both_words_are_known() -> None:
    glosses = Glosses(
        dutch={"toen": frozenset({"then", "when"}), "school": frozenset({"school"})},
        frisian={"doe": frozenset({"then"}), "skoalle": frozenset({"school"})},
    )
    assert glosses.translation("toen", "doe") is True
    assert glosses.translation("toen", "skoalle") is False
    assert glosses.translation("toen", "momint") is None


def test_sentences_split_a_long_item_into_utterances() -> None:
    item = Utterance(
        "a.m4a", "Toen sei hy: net... ... jongen. Kom! Ik ... Net", "fris", "s", 9.0
    )
    segments = [t.segment for t in tokens([item], [""], TAGGER, sentences=True)]
    assert segments == [0, 0, 0, 0, 0, 1, 2, 3]


def test_same_utterance_keeps_only_utterances_with_both_groups() -> None:
    toks = [
        tok("u", "toen", "nl", wrong=True, item=0),
        tok("u", "sei", "fy", item=0),
        *[tok("u", "hy", "fy", wrong=True, item=1) for _ in range(3)],
    ]
    tag = np.array([t.tag for t in toks])
    same = same_utterance(toks, tag == "nl", tag == "fy")
    assert same.tolist() == [True, True, False, False, False]
    assert Bootstrap(toks).rate((tag == "fy") & same)[0].rate == 0.0


def test_interval_skips_draws_without_the_group() -> None:
    toks = [tok("a", "toen", "nl", wrong=True)] + [
        tok(f"u{i}", "sei", "fy") for i in range(8)
    ]
    rate, _ = Bootstrap(toks).rate(np.array([True] + [False] * 8))
    assert (rate.rate, rate.low, rate.high) == (1.0, 1.0, 1.0)


def test_matched_difference_uses_the_same_cells_in_every_draw() -> None:
    short = [tok(f"u{i}", "a", tag) for i in range(4) for tag in ("nl", "fy")]
    long = [tok(f"u{i}", "bbbbbbb", "nl", wrong=True) for i in range(4)]
    toks = [*short, *long, tok("u0", "ccccccc", "fy")]
    tag = np.array([t.tag for t in toks])
    cells = np.array([len(t.word) for t in toks])
    result = Bootstrap(toks).standardized(tag == "nl", tag == "fy", cells)
    assert result is not None
    assert result[2].low == 0.0


def test_lenient_scoring_forgives_dutch_words_or_both_sides() -> None:
    equivalence = Equivalence(
        TAGGER,
        Glosses(
            dutch={"toen": frozenset({"then"}), "heel": frozenset({"very"})},
            frisian={"doe": frozenset({"then"}), "hiel": frozenset({"very"})},
        ),
        verdicts={
            ("kom", "kim"): Review("equivalent", "spelling variant"),
            ("hy", "hij"): Review("equivalent", "other language"),
            ("sei", "zei"): Review("unsure"),
        },
    )

    def sub(word: str, tag: Tag, hyp: str, bracket: Bracket = "") -> Token:
        return Token("u", "s", 0, 0, 0, word, tag, bracket, "sub", hyp)

    toks = [
        sub("toen", "nl", "doe"),
        sub("hiel", "fy", "heel"),
        sub("kom", "shared", "kim", bracket="switch"),
        sub("sei", "fy", "zei"),
        sub("hy", "fy", "hij"),
        Token("u", "s", 0, 0, 0, "toen", "nl", "", "del", ""),
    ]
    accepted = {
        scoring: [t.outcome == "ok" for t in equivalence.rescore(toks, scoring)]
        for scoring in equivalence.scorings
    }
    assert accepted == {
        "strict": [False] * 6,
        "one-sided Wiktionary": [True, False, False, False, False, False],
        "symmetric Wiktionary": [True, True, False, False, False, False],
        "one-sided reviewed": [False, False, True, False, False, False],
        "symmetric reviewed": [False, False, True, False, True, False],
        "symmetric language only": [False, False, False, False, True, False],
    }
