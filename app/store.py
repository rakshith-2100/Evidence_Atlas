"""File-based storage for one run (Postgres comes in phase 4).

data/runs/<run_id>/
  meta.json        topic, created time
  papers.json      list[Paper]
  claims.json      list[Claim]
  ...              any other named collection
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter

T = TypeVar("T", bound=BaseModel)

_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def _slug(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:limit].rstrip("-") or "run"


def _atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class RunStore:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @classmethod
    def create(cls, runs_dir: Path, topic: str) -> "RunStore":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_dir = Path(runs_dir) / f"{stamp}-{_slug(topic)}"
        n = 1
        while run_dir.exists():
            n += 1
            run_dir = Path(runs_dir) / f"{stamp}-{_slug(topic)}-{n}"
        store = cls(run_dir)
        store.save_json("meta", {"topic": topic, "created": stamp})
        return store

    def _path(self, name: str) -> Path:
        if not _NAME.match(name):
            raise ValueError(f"bad collection name {name!r}")
        return self.run_dir / f"{name}.json"

    def save_json(self, name: str, data: Any) -> None:
        _atomic_write(self._path(name), json.dumps(data, indent=2, ensure_ascii=False))

    def load_json(self, name: str, default: Any = None) -> Any:
        path = self._path(name)
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)

    def save_models(self, name: str, items: list[BaseModel]) -> None:
        self.save_json(name, [m.model_dump(mode="json") for m in items])

    def load_models(self, name: str, model: type[T]) -> list[T]:
        raw = self.load_json(name, default=[])
        return TypeAdapter(list[model]).validate_python(raw)
