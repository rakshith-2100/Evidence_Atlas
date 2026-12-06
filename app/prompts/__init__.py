"""Prompts live as Markdown files next to this module: app/prompts/<name>.md.

A file may start with one HTML comment (<!-- ... -->) for people; it is not sent to the model.
Placeholders like {audience} are filled by the code that uses the prompt, with str.format.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent
_HEADER = re.compile(r"\A<!--.*?-->\n", re.S)


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt {name!r} not found: {path}")
    return _HEADER.sub("", path.read_text(encoding="utf-8"), count=1)
