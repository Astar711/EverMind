from contextlib import closing

import pytest

from evermind.applications.adaptive_learning import AdaptiveLearning
from evermind.storage import connect


@pytest.fixture
def learning():
    with closing(connect(":memory:")) as db:
        yield AdaptiveLearning(db)


def test_requires_independent_examples_and_rejects_non_improvement(learning):
    with pytest.raises(ValueError):
        learning.feedback("RAG", "是")
    learning.feedback("RAG", True)
    learning.feedback("MCP", False)
    with pytest.raises(ValueError):
        learning.propose()
    learning.feedback("RAG", False)
    learning.feedback("MCP", True)
    proposal = learning.propose()
    assert proposal["topic"] == "RAG"
    assert proposal["status"] == "rejected"
    assert proposal["metrics"]["candidate"] == 0
    with pytest.raises(ValueError):
        learning.apply(proposal["id"], confirmed=True)
    assert learning.current()["topic"] == ""


def test_feedback_or_rollback_invalidates_previous_approval_targets(learning):
    for _ in range(2):
        learning.feedback("RAG", True, "有帮助")
        learning.feedback("MCP", False)
    old = learning.propose()
    assert old["metrics"]["training_samples"] == old["metrics"]["held_out_samples"] == 2
    assert old["metrics"]["baseline"] == 0.5
    assert old["status"] == "eligible"
    with pytest.raises(ValueError):
        learning.apply(old["id"])
    learning.feedback("RAG", True)
    with pytest.raises(ValueError):
        learning.apply(old["id"], confirmed=True)
    proposal = learning.propose()
    duplicate = learning.propose()
    assert learning.apply(proposal["id"], confirmed=True)["topic"] == "RAG"
    with pytest.raises(ValueError):
        learning.apply(duplicate["id"], confirmed=True)
    assert learning.propose()["status"] == "rejected"
    assert learning.rollback()["topic"] == ""
    assert len(learning.revisions()) == 2
    assert learning.history()[1]["status"] == "applied"
    assert learning.feedback_history()[0]["note"] == "有帮助"
    with pytest.raises(ValueError):
        learning.rollback()
    with pytest.raises(ValueError):
        learning.apply(proposal["id"], confirmed=True)
