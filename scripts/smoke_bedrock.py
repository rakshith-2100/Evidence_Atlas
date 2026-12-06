"""Live smoke test: one real call per model role, through app.llm.

Costs a fraction of a cent. Never prints credentials.
Usage:  python -m scripts.smoke_bedrock            (all roles)
        python -m scripts.smoke_bedrock screen agent
"""
import sys

from pydantic import BaseModel

from app.config import load_settings
from app.llm import LLM, LLMError

PROMPT = "In one sentence, what is a systematic review?"


class ScreenResult(BaseModel):
    label: str
    reason: str


def main(roles: list[str]) -> int:
    settings = load_settings()
    llm = LLM(settings, run_id="smoke")
    ok = True
    for role in roles or list(settings.models):
        model = settings.model_for(role)
        try:
            if role == "screen":
                out = llm.call_json(
                    "screen",
                    "You screen papers for a literature review. label is keep, maybe or drop.",
                    "Topic: does sleep improve motor skill learning?\n"
                    "Paper: 'Overnight consolidation of finger-tapping sequences in adults'.",
                    ScreenResult,
                    step="smoke",
                )
                reply = f"{out.label} ({out.reason})"
            else:
                r = llm.call(role, "", [{"role": "user", "content": [{"text": PROMPT}]}],
                             max_tokens=300, step="smoke")
                reply = r.text
            print(f"PASS {role:8} {model:28} {reply[:110]}")
        except LLMError as e:
            ok = False
            print(f"FAIL {role:8} {model:28} {e}")
    t = llm.totals
    print(f"\n{t.calls} calls, {t.input_tokens} in / {t.output_tokens} out tokens, ~${t.cost_usd:.5f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
