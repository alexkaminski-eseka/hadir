"""Patient chat-link tokens."""

from __future__ import annotations

import base64
from datetime import timedelta

import pytest

from hadir.engagement.application.tokens import PatientTokens
from hadir.shared.errors import NotPermitted


@pytest.fixture
def tokens(clock) -> PatientTokens:
    return PatientTokens(clock=clock, ttl=timedelta(hours=24))


def test_a_token_opens_exactly_one_conversation(tokens):
    first = tokens.issue("cnv-1")
    second = tokens.issue("cnv-2")

    assert tokens.resolve(first) == "cnv-1"
    assert tokens.resolve(second) == "cnv-2"


def test_tokens_are_long_random_and_unrelated_to_ids(tokens):
    issued = [tokens.issue("cnv-1") for _ in range(50)]

    assert len(set(issued)) == 50  # even for the same conversation
    for token in issued:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        assert len(raw) * 8 >= 128
        assert "cnv" not in token


def test_an_unknown_or_altered_token_is_refused(tokens):
    token = tokens.issue("cnv-1")

    with pytest.raises(NotPermitted):
        tokens.resolve("not-a-token")
    with pytest.raises(NotPermitted):
        tokens.resolve(token[:-1] + ("A" if token[-1] != "A" else "B"))


def test_a_token_expires(tokens, clock):
    token = tokens.issue("cnv-1")

    clock.advance(hours=23, minutes=59)
    assert tokens.resolve(token) == "cnv-1"

    clock.advance(minutes=1)
    with pytest.raises(NotPermitted):
        tokens.resolve(token)


def test_the_server_keeps_only_a_hash_of_the_token(tokens):
    token = tokens.issue("cnv-1")
    assert token not in str(vars(tokens))


def test_all_links_can_be_revoked_at_once(tokens):
    token = tokens.issue("cnv-1")
    tokens.revoke_all()
    with pytest.raises(NotPermitted):
        tokens.resolve(token)
