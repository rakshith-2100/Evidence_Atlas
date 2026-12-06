"""LangSmith tracing is off unless configured, and .env values never override real env vars."""
from app import tracing


def test_off_without_key(monkeypatch):
    for k in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(tracing, "load_env", lambda: None)
    assert not tracing.enabled()
    with tracing.command("x") as nothing:
        assert nothing is None
    with tracing.model_call("step", "m", {"a": 1}) as out:
        out["k"] = 1  # accepted, not sent


def test_export_env_only_langsmith_keys_and_env_wins(monkeypatch):
    env = {"LANGSMITH_PROJECT": "mine"}
    monkeypatch.setattr(tracing.os, "environ", env)  # a private copy: nothing leaks into other tests
    tracing.export_env({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "k", "LANGSMITH_PROJECT": "other",
                        "AWS_SECRET_ACCESS_KEY": "secret"})
    assert env["LANGSMITH_PROJECT"] == "mine"
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert tracing.enabled()
