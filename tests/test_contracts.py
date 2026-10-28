import pytest
from pydantic import ValidationError

from querypal.contracts import AskResult, SQLCandidate, User


def test_ask_result_status_is_restricted():
    with pytest.raises(ValidationError):
        AskResult(status="maybe")


def test_user_role_is_restricted():
    with pytest.raises(ValidationError):
        User(id="u1", role="admin")


def test_candidate_defaults():
    c = SQLCandidate(engine="none", sql="")
    assert c.interpretation == "" and c.logprob is None
