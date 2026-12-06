"""view_figure (architecture section 5): ask a vision model about a figure.

The answer is an estimate read off an image, never a quote. Claims keep the
caption as their checked quote and carry the reading separately, labelled.
"""
from __future__ import annotations

from pathlib import Path

from app.llm import LLM
from app.parse.fetch import fetch_image
from app.schemas import Node
from app.prompts import load_prompt

MAX_IMAGE_BYTES = 3_750_000  # Bedrock's per-image limit

SYSTEM = load_prompt("figure_reader")


def view_figure(llm: LLM, node: Node, question: str, raw_dir: Path) -> str:
    """Raises on failure (no image, unsupported format, model error): the caller reports it."""
    if node.type != "figure":
        raise ValueError(f"{node.node_id} is a {node.type}, not a figure")
    if not node.image_url:
        raise ValueError(f"{node.node_id} has no image the vision model can see (only the caption)")
    data, fmt = fetch_image(node.image_url, raw_dir)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{node.node_id}: image is {len(data) // 1000} kB, over the vision model's limit")
    r = llm.call("vision", SYSTEM, [{"role": "user", "content": [
        {"image": {"format": fmt, "source": {"bytes": data}}},
        {"text": f"Caption: {node.text}\n\nQuestion: {question}"},
    ]}], max_tokens=600, step="view_figure")
    return " ".join(r.text.split())
