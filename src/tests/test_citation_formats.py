"""Citation formats and sentence splitting found in collected answers (2026-12-22)."""

import pytest

from src.generation.generator import RAGGenerator

# Answer to "What happens to my account data, store credit, and subscriptions when I delete
# my account?": gpt-oss line-reference citations were not recognised, so nothing was enforced.
LINE_REFS = ("All personal data is erased within 30 days of the deletion request "
             "[1\u2020L1-L3][4\u2020L1-L4].\n"
             "Any remaining store credit is forfeited upon account deletion[1\u2020L4-L5].\n"
             "Active subscriptions are cancelled immediately, and no refund is issued for the "
             "current billing period[1\u2020L5-L6].")

# Answer to the shipping-addresses question: split after "U.S." left "territories [Source 2]."
ABBREVIATION = ("You can save up to 10 shipping addresses in your account [Source 1]. "
                "Free standard shipping is limited to the continental United States and does "
                "not apply to Alaska, Hawaii, or U.S. territories [Source 2].")


@pytest.fixture
def gen():
    return RAGGenerator()


def test_line_reference_citations_are_normalised(gen):
    out = gen._normalise_citations(LINE_REFS)
    assert "\u2020" not in out
    assert "request [Source 1] [Source 4]." in out
    assert "deletion [Source 1]." in out
    assert gen._cited_ids(out) == {1, 4}


def test_line_reference_answer_keeps_every_claim(gen):
    out = gen._enforce_citations(gen._normalise_citations(LINE_REFS), n_sources=8)
    assert out.count("[Source 1]") == 3
    assert "store credit is forfeited" in out and "no refund is issued" in out


def test_other_bracket_forms():
    assert RAGGenerator._normalise_citations("Yes [2].") == "Yes [Source 2]."
    assert RAGGenerator._normalise_citations("Yes\u30103\u3011.") == "Yes [Source 3]."
    assert RAGGenerator._normalise_citations("Yes [Source 1].") == "Yes [Source 1]."


def test_abbreviation_does_not_split_a_cited_sentence(gen):
    out = gen._enforce_citations(ABBREVIATION, n_sources=6)
    assert out == ABBREVIATION


def test_sentence_after_abbreviation_with_capital_still_splits(gen):
    text = ("Orders ship within the U.S. Shipping to other regions is described in detail "
            "elsewhere on our website for customers.")
    assert len(gen._split_sentences(text)) == 2


def test_eg_never_ends_a_sentence():
    parts = RAGGenerator._split_sentences(
        "Ships to select countries, e.g. Canada and Japan [Source 1]. Customs apply [Source 1].")
    assert parts == ["Ships to select countries, e.g. Canada and Japan [Source 1].",
                     "Customs apply [Source 1]."]
