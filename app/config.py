"""Settings: credentials, region, model IDs per role, data paths.

Values are read from, in increasing priority:
  1. bedrock.txt   (legacy, kept so the existing file keeps working)
  2. .env          (preferred place for local secrets)
  3. real environment variables
Neither file is ever written to, and secrets are never printed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Starting choices from the architecture (section 3). Override per role with
# MODEL_<ROLE>, e.g. MODEL_WRITE=zai.glm-5
DEFAULT_MODELS: dict[str, str] = {
    "screen": "amazon.nova-micro-v1:0",
    "summary": "openai.gpt-oss-20b-1:0",
    "agent": "deepseek.v3.2",
    # Phase 4 lead agent and collectors (the whole-paper extractor stays on "agent"). Chosen 4 Dec 2026:
    # on example-mistral, 4 runs cost $0.06-0.07 each (DeepSeek: $0.20-0.31) with 9-10/14 gold found
    # and 96-100% supported (DeepSeek: 9-11/14, 89-96%).
    "collector": "openai.gpt-oss-120b-1:0",
    "verify": "qwen.qwen3-next-80b-a3b",
    "write": "zai.glm-5",  # chosen after the writer bake-off on 4 Dec 2026 (scripts.phase2 bakeoff)
    # Phase 4. Vision: Nova Lite first (architecture); qwen.qwen3-vl-235b-a22b reads charts better but
    # is the verifier's family and about 15x the input tokens per image.
    "vision": "amazon.nova-lite-v1:0",
    # Titan: an Amazon model, so no Marketplace subscription. On 4 Dec 2026 cohere.embed-v4:0 and
    # cohere.rerank-v3-5:0 worked once, then were refused (INVALID_PAYMENT_INSTRUMENT on the
    # Marketplace subscription). Set MODEL_EMBED=cohere.embed-v4:0 once that is fixed.
    "embed": "amazon.titan-embed-text-v2:0",
    # Via InvokeModel (the bedrock:Rerank API is denied for this account). If it fails, search falls
    # back to BM25 + embeddings fused by rank. Set MODEL_RERANK=none to turn it off.
    "rerank": "cohere.rerank-v3-5:0",
}

# Writer candidates from the architecture, as listed in us-east-1 on 3 Dec 2026.
WRITER_CANDIDATES = ["zai.glm-5", "moonshotai.kimi-k2.5", "mistral.mistral-large-3-675b-instruct"]

# Older variable names in bedrock.txt that map onto roles.
_LEGACY_ROLE_KEYS = {
    "BEDROCK_MODEL_ID": "agent",
    "BEDROCK_CHEAP_MODEL_ID": "screen",
}

_REGION_PREFIXES = ("us.", "eu.", "apac.", "global.")


def read_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines. Missing file -> empty dict."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def model_family(model_id: str) -> str:
    """'us.deepseek.v3.2' -> 'deepseek'."""
    for prefix in _REGION_PREFIXES:
        if model_id.startswith(prefix):
            model_id = model_id[len(prefix):]
            break
    return model_id.split(".", 1)[0]


@dataclass(frozen=True)
class Settings:
    region: str = "us-east-1"
    aws_access_key_id: str | None = field(default=None, repr=False)
    aws_secret_access_key: str | None = field(default=None, repr=False)
    aws_session_token: str | None = field(default=None, repr=False)
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    data_dir: Path = ROOT / "data"
    max_tokens: int = 4000
    semantic_scholar_api_key: str | None = field(default=None, repr=False)
    openalex_api_key: str | None = field(default=None, repr=False)

    def model_for(self, role: str) -> str:
        try:
            return self.models[role]
        except KeyError:
            raise KeyError(f"Unknown model role {role!r}. Known: {sorted(self.models)}") from None

    def check(self) -> None:
        """Principle 3: the verifier must be a different family from the extractor
        (claim check) and from the writer (sentence check)."""
        verifier = model_family(self.models["verify"])
        for role, what in (("agent", "extractor"), ("collector", "collector"), ("write", "writer")):
            if verifier == model_family(self.models[role]):
                raise ValueError(
                    f"Verifier and {what} use the same model family ({verifier}). "
                    "Pick a different verifier."
                )

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def usage_log(self) -> Path:
        return self.data_dir / "usage.jsonl"


def load_settings(root: Path = ROOT, environ: dict[str, str] | None = None) -> Settings:
    env: dict[str, str] = {}
    env.update(read_env_file(root / "bedrock.txt"))
    env.update(read_env_file(root / ".env"))
    if environ is None:
        from app import tracing  # LangSmith reads its settings from the process environment
        tracing.export_env(env)
    env.update(os.environ if environ is None else environ)

    models = dict(DEFAULT_MODELS)
    for key, role in _LEGACY_ROLE_KEYS.items():
        if env.get(key):
            models[role] = env[key]
    for role in list(models):
        override = env.get(f"MODEL_{role.upper()}")
        if override:
            models[role] = override

    settings = Settings(
        region=env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or "us-east-1",
        aws_access_key_id=env.get("AWS_ACCESS_KEY_ID") or None,
        aws_secret_access_key=env.get("AWS_SECRET_ACCESS_KEY") or None,
        aws_session_token=env.get("AWS_SESSION_TOKEN") or None,
        models=models,
        data_dir=Path(env.get("EVIDENCE_ATLAS_DATA_DIR") or root / "data"),
        max_tokens=int(env.get("LLM_MAX_TOKENS") or 4000),
        semantic_scholar_api_key=env.get("SEMANTIC_SCHOLAR_API_KEY") or None,
        openalex_api_key=env.get("OPENALEX_API_KEY") or None,
    )
    settings.check()
    return settings
