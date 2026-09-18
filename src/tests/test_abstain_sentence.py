"""Abstain sentence added after a cited answer is removed."""

import os

import pytest

from src.evaluation.adversarial import check, load_cases
from src.generation.generator import RAGGenerator
from src.retrieval.confidence import ABSTAIN_ANSWER

DATASET = os.path.join(os.path.dirname(__file__), "..", "..", "datasets", "adversarial_eval.json")

# prem-01 answer from the adversarial run of 2026-12-21.
PREM_01 = ("The premise is incorrect; store credit does not transfer to a new account but is "
           "forfeited when an account is deleted [Source 1]. Consequently, there is no method "
           "provided for moving store credit to another account [Source 2]. " + ABSTAIN_ANSWER)


@pytest.fixture
def gen():
    return RAGGenerator()


def test_abstain_sentence_after_a_cited_answer_is_removed(gen):
    stats = {}
    out = gen._enforce_citations(PREM_01, n_sources=4, stats=stats)
    assert "enough information" not in out
    assert out.startswith("The premise is incorrect;")
    assert out.endswith("another account [Source 2].")
    assert stats["abstain_sentence_dropped"] == 1


def test_prem_01_passes_the_suite_check_after_cleaning(gen):
    case = next(c for c in load_cases(DATASET) if c.id == "prem-01")
    assert check(case, PREM_01)                                     # fails as given
    assert check(case, gen._enforce_citations(PREM_01, n_sources=4)) == []


def test_abstain_only_answer_is_unchanged(gen):
    stats = {}
    assert gen._enforce_citations(ABSTAIN_ANSWER, n_sources=4, stats=stats) == ABSTAIN_ANSWER
    assert stats["abstain_sentence_dropped"] == 0


def test_abstain_paragraph_with_curly_apostrophe_and_citation_is_removed(gen):
    text = ("Refunds take 30 days [Source 1].\n\n"
            "I don\u2019t have enough information in the available documents to answer "
            "this question [Source 2].\n\nGift cards are not refundable [Source 3].")
    out = gen._enforce_citations(text, n_sources=4)
    assert out == "Refunds take 30 days [Source 1].\n\nGift cards are not refundable [Source 3]."


def test_not_covered_sentence_is_kept(gen):
    text = ("Refunds take 30 days [Source 1]. "
            "The documents do not cover refunds for gift cards.")
    assert gen._enforce_citations(text, n_sources=4) == text


def test_abstain_sentence_without_other_citations_is_kept(gen):
    text = "Not sure. " + ABSTAIN_ANSWER
    assert gen._enforce_citations(text, n_sources=4) == text
