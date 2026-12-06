"""LangSmith tracing, off unless a LangSmith API key is configured.

Put these in .env (or the environment) to turn it on:
  LANGSMITH_TRACING=true
  LANGSMITH_API_KEY=lsv2_...
  LANGSMITH_PROJECT=evidence-atlas      (optional)
  LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   (optional, EU data region)

What is sent: every model call's prompt, reply, token counts and cost estimate, grouped
under one trace per command (e.g. "phase4 run example-mistral"). Paper text and claims
are part of the prompts. AWS credentials are never part of a trace.

Worker threads: use `Pool` instead of ThreadPoolExecutor so calls made in threads stay
inside the command's trace (a plain pool would make each call its own trace).
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from langsmith import run_helpers
from langsmith.utils import ContextThreadPoolExecutor as Pool  # noqa: F401  (re-exported)

DEFAULT_PROJECT = "evidence-atlas"


def export_env(values: dict[str, str]) -> None:
    """Copy LANGSMITH_* settings read from .env into the process environment, where the
    LangSmith and LangChain libraries look for them. Real environment variables win."""
    for key, value in values.items():
        if key.startswith("LANGSMITH_") and value:
            os.environ.setdefault(key, value)
    if enabled():
        os.environ.setdefault("LANGSMITH_PROJECT", DEFAULT_PROJECT)


def enabled() -> bool:
    flag = (os.environ.get("LANGSMITH_TRACING") or os.environ.get("LANGCHAIN_TRACING_V2") or "").lower()
    key = os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")
    return flag in ("true", "1", "yes") and bool(key)


def load_env() -> None:
    """Read LANGSMITH_* settings from bedrock.txt and .env (load_settings does the same)."""
    from app.config import ROOT, read_env_file
    export_env({**read_env_file(ROOT / "bedrock.txt"), **read_env_file(ROOT / ".env")})


@contextmanager
def command(name: str, inputs: dict[str, Any] | None = None) -> Iterator[None]:
    """One root trace for a CLI command; every model call inside nests under it."""
    load_env()
    if not enabled():
        yield
        return
    clean = {k: (str(v) if isinstance(v, Path) else v) for k, v in (inputs or {}).items()}
    with run_helpers.trace(name, run_type="chain", inputs=clean, tags=["evidence-atlas"]):
        yield


@contextmanager
def model_call(step: str, model_id: str, inputs: dict[str, Any]) -> Iterator[dict]:
    """A span for one Bedrock call. Fill the yielded dict with outputs and usage."""
    out: dict[str, Any] = {}
    if not enabled():
        yield out
        return
    meta = {"ls_provider": "amazon_bedrock", "ls_model_name": model_id, "ls_model_type": "chat"}
    with run_helpers.trace(step, run_type="llm", inputs=inputs, metadata=meta) as run:
        try:
            yield out
        finally:
            run.end(outputs=out)
