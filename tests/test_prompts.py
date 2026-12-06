"""Prompts are Markdown files; skills are SKILL.md files with valid frontmatter."""
import re

import pytest

from app.prompts import PROMPTS_DIR, load_prompt
from app.agent.deep import SKILLS_DIR


@pytest.mark.parametrize("path", sorted(PROMPTS_DIR.glob("*.md")), ids=lambda p: p.stem)
def test_prompt_loads_without_header(path):
    text = load_prompt(path.stem)
    assert text.strip() and not text.startswith("<!--")


def test_missing_prompt_is_a_clear_error():
    with pytest.raises(FileNotFoundError):
        load_prompt("no-such-prompt")


@pytest.mark.parametrize("path", sorted(SKILLS_DIR.glob("*/SKILL.md")), ids=lambda p: p.parent.name)
def test_skill_frontmatter(path):
    text = path.read_text(encoding="utf-8")
    m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", text)
    assert m, "SKILL.md must start with name and description frontmatter"
    assert m.group(1) == path.parent.name and len(m.group(2)) <= 1024
