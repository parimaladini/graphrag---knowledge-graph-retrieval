import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test may call a paid API, whatever is in .env."""
    monkeypatch.setattr(get_settings(), "llm_mode", "offline")
