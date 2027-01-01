import pytest

from backend import limits


@pytest.fixture(autouse=True)
def fresh_limits(monkeypatch):
    """Every test starts with unused limits and the default values, whatever .env says."""
    for name in ("QUESTIONS_PER_HOUR", "QUESTIONS_PER_DAY", "INGESTS_PER_HOUR", "INGESTS_PER_DAY"):
        monkeypatch.delenv(name, raising=False)
    limits.reset()
    yield
    limits.reset()
