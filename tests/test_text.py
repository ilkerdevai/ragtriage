import pytest

from ragtriage.text import coverage, fold, is_informative, is_refusal, numbers, polarity, tokens, unsupported_numbers


def test_fold_handles_turkish_and_accents():
    assert fold("İSTANBUL Iğdır") == "istanbul igdir"
    assert fold("Café") == "cafe"


def test_thousands_separators_are_normalised():
    assert numbers("1,200 requests") == {"1200"}
    assert numbers("3.5 seconds") == {"3.5"}


def test_light_stemming_matches_inflections():
    assert tokens("refunded days plans")[0] == tokens("refund")[0]
    assert tokens("days") == tokens("day")
    assert tokens("includes") == tokens("include") == tokens("included")


def test_coverage_counts_content_words():
    assert coverage("14 days", "a 14-day free trial") == 1.0
    assert coverage("storage quota", "the workspace has reached its storage quota") == 1.0
    assert coverage("storage quota", "nothing relevant here") == 0.0


def test_coverage_is_strict_about_numbers():
    assert coverage("600 requests per minute", "60 requests per minute") <= 0.5
    assert coverage("99.95% uptime", "99.9% uptime") <= 0.5


def test_unsupported_numbers():
    assert unsupported_numbers("up to 100 guests", "up to 25 guest users") == ["100"]
    assert unsupported_numbers("up to 25 guests", "up to 25 guest users") == []


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know.",
        "The documentation doesn't specify how long logs are kept.",
        "This is not mentioned in the provided context.",
        "There is not enough information to answer.",
        "I'm sorry, but I don't have information about that.",
        "I do not have access to that information.",
        "The documents don't say.",
        "The context does not address this question.",
        "I'm not able to find an answer in the provided context.",
        "I couldn't locate anything about this.",
        "",
    ],
)
def test_refusals(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Audit logs are kept for 400 days.",
        "No, it is not possible.",
        "You don't have to rotate keys; they rotate every 90 days.",
    ],
)
def test_non_refusals(answer):
    assert not is_refusal(answer)


def test_polarity_and_informativeness():
    assert polarity("Yes, with AES-256") == "yes"
    assert polarity("No. It is fixed.") == "no"
    assert polarity("Audit logs are kept") is None
    assert not is_informative("Yes")
    assert not is_informative(None)
    assert is_informative("Frankfurt")
    assert is_informative("25")
