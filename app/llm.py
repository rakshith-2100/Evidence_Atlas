"""Model router for Bedrock (Converse API).

- call():       one request by role ("screen", "agent", "verify", ...)
- call_json():  request + parse + Pydantic validation, re-asking on bad output
- tool_spec():  turn a Pydantic model into a Converse tool definition
Every call is logged with tokens and estimated cost (data/usage.jsonl), and traced in
LangSmith when that is configured (app/tracing.py).
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import boto3
from botocore.config import Config
from botocore.exceptions import (ClientError, ConnectionClosedError, EndpointConnectionError, ReadTimeoutError,
                                 ResponseStreamingError)
from urllib3.exceptions import ProtocolError
from urllib3.exceptions import ReadTimeoutError as Urllib3ReadTimeout

from pydantic import BaseModel, ValidationError

from app import tracing
from app.config import Settings, load_settings

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output), from the architecture, 3 Dec 2026.
# Estimates only: check your region's pricing.
PRICES: dict[str, tuple[float, float]] = {
    "amazon.nova-micro-v1:0": (0.035, 0.14),
    "amazon.nova-lite-v1:0": (0.06, 0.24),
    "openai.gpt-oss-20b-1:0": (0.07, 0.30),
    "openai.gpt-oss-120b-1:0": (0.15, 0.60),
    "deepseek.v3.2": (0.62, 1.85),
    "qwen.qwen3-next-80b-a3b": (0.15, 1.20),
    "qwen.qwen3-vl-235b-a22b": (0.53, 2.66),
    "zai.glm-5": (1.00, 3.20),
    "moonshotai.kimi-k2.5": (0.60, 3.00),
    "mistral.mistral-large-3-675b-instruct": (0.50, 1.50),
    "cohere.embed-v4:0": (0.12, 0.0),
    "amazon.titan-embed-text-v2:0": (0.02, 0.0),
}
# Rerank is priced per query (one query scores up to 100 documents). Cohere Rerank 3.5 list price.
RERANK_PER_QUERY: dict[str, float] = {"cohere.rerank-v3-5:0": 0.002}

_REGION_PREFIXES = ("us.", "eu.", "apac.", "global.")
_RETRYABLE = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "ModelNotReadyException",
    "InternalServerException",
    "ModelTimeoutException",
}


class LLMError(RuntimeError):
    pass


def estimate_cost(model_id: str, input_tokens: int, output_tokens: int) -> float | None:
    base = model_id
    for prefix in _REGION_PREFIXES:
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    price = PRICES.get(base)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


@dataclass
class LLMResult:
    role: str
    model_id: str
    text: str
    tool_uses: list[dict]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float | None
    message: dict  # assistant message, ready to append to a conversation


@dataclass
class UsageTotals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    by_step: dict[str, dict[str, float]] = field(default_factory=dict)

    def add(self, step: str, r: LLMResult) -> None:
        self.calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.cost_usd += r.cost_usd or 0.0
        s = self.by_step.setdefault(step, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        s["calls"] += 1
        s["input_tokens"] += r.input_tokens
        s["output_tokens"] += r.output_tokens
        s["cost_usd"] += r.cost_usd or 0.0


def tool_spec(name: str, description: str, model: type[BaseModel]) -> dict:
    """Converse toolSpec whose input schema is a Pydantic model."""
    return {
        "toolSpec": {
            "name": name,
            "description": description,
            "inputSchema": {"json": model.model_json_schema()},
        }
    }


class StreamDeadline(RuntimeError):
    """A streamed reply took longer than the per-call limit (bytes trickled in, so no read timeout fired)."""


MAX_CALL_SECONDS = 600


def collect_stream(events, deadline_s: float | None = MAX_CALL_SECONDS) -> dict:
    """Assemble ConverseStream events into the same shape Converse returns.
    A stream that trickles past deadline_s is abandoned: a read timeout alone was seen to never fire."""
    blocks: dict[int, dict] = {}
    stop_reason = ""
    usage: dict = {}
    t0 = time.monotonic()
    for ev in events:
        if deadline_s is not None and time.monotonic() - t0 > deadline_s:
            raise StreamDeadline(f"stream still running after {deadline_s:.0f}s")
        if "contentBlockStart" in ev:
            start = ev["contentBlockStart"]
            tool = start.get("start", {}).get("toolUse")
            if tool:
                blocks[start["contentBlockIndex"]] = {"toolUse": {**tool, "_input": ""}}
        elif "contentBlockDelta" in ev:
            d = ev["contentBlockDelta"]
            idx, delta = d["contentBlockIndex"], d["delta"]
            if "text" in delta:
                blocks.setdefault(idx, {"text": ""})
                blocks[idx]["text"] = blocks[idx].get("text", "") + delta["text"]
            elif "toolUse" in delta:
                blocks.setdefault(idx, {"toolUse": {"_input": ""}})
                blocks[idx]["toolUse"]["_input"] += delta["toolUse"].get("input", "")
            # reasoningContent deltas are dropped: they are not part of the answer
        elif "messageStop" in ev:
            stop_reason = ev["messageStop"].get("stopReason", "")
        elif "metadata" in ev:
            usage = ev["metadata"].get("usage", {})

    content = []
    for idx in sorted(blocks):
        b = blocks[idx]
        if "toolUse" in b:
            tu = b["toolUse"]
            raw = tu.pop("_input", "")
            try:
                tu["input"] = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                tu["input"] = {"_unparsed": raw}
            content.append({"toolUse": tu})
        elif b.get("text"):
            content.append({"text": b["text"]})
    return {"output": {"message": {"role": "assistant", "content": content}},
            "stopReason": stop_reason, "usage": usage}


def _usage(r: LLMResult) -> dict:
    """Token counts in the shape LangSmith reads from an llm run's outputs."""
    u: dict[str, float] = {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
         "total_tokens": r.input_tokens + r.output_tokens}
    if r.cost_usd is not None:
        u["total_cost"] = round(r.cost_usd, 8)
    return u


def extract_json(text: str) -> Any:
    """Parse JSON from a reply that may have code fences or chatter around it."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    candidate = candidate.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (candidate.find("{"), candidate.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON object or array found in reply")
    start = min(starts)
    end = max(candidate.rfind("}"), candidate.rfind("]"))
    if end <= start:
        raise ValueError("no complete JSON object or array found in reply")
    return json.loads(candidate[start : end + 1])


# Network failures, including a stream that breaks or stalls halfway: safe to retry, nothing was returned yet.
_NETWORK_ERRORS = (ReadTimeoutError, EndpointConnectionError, ConnectionClosedError, ResponseStreamingError,
                   ProtocolError, Urllib3ReadTimeout, StreamDeadline)  # urllib3's own timeout escapes mid-stream


class LLM:
    def __init__(
        self,
        settings: Settings | None = None,
        client: Any = None,
        usage_log: Path | None = None,
        run_id: str | None = None,
        max_retries: int = 4,
    ):
        self.settings = settings or load_settings()
        self.client = client or self._make_client()
        self.usage_log = usage_log if usage_log is not None else self.settings.usage_log
        self.run_id = run_id
        self.max_retries = max_retries
        self.totals = UsageTotals()
        self._lock = threading.Lock()
        self._resolved: dict[str, str] = {}  # model id -> id that actually works

    def _make_client(self):
        s = self.settings
        session = boto3.Session(
            aws_access_key_id=s.aws_access_key_id,
            aws_secret_access_key=s.aws_secret_access_key,
            aws_session_token=s.aws_session_token,
            region_name=s.region,
        )
        # Streaming keeps bytes flowing, so a short read timeout only fires on a real stall.
        # No botocore retries: _converse_with_retries does them, and stacking both turned one stall
        # into about 12 x 120 s of waiting.
        cfg = Config(retries={"total_max_attempts": 1, "mode": "standard"}, read_timeout=120)
        return session.client("bedrock-runtime", config=cfg)

    def _invoke(self, model_id: str, kwargs: dict) -> dict:
        """One request. Uses ConverseStream when available: non-streaming Converse
        calls with long outputs were seen to stall for many minutes on Bedrock."""
        if hasattr(self.client, "converse_stream"):
            resp = self.client.converse_stream(modelId=model_id, **kwargs)
            return collect_stream(resp["stream"])
        return self.client.converse(modelId=model_id, **kwargs)

    # ------------------------------------------------------------ core call

    def call(
        self,
        role: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        step: str | None = None,
    ) -> LLMResult:
        model_id = self.settings.model_for(role)
        kwargs: dict[str, Any] = {
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": max_tokens or self.settings.max_tokens,
                "temperature": temperature,
            },
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = {"tools": tools}

        with tracing.model_call(step or role, model_id, {"system": system, "messages": messages,
                                                         "tools": [t["toolSpec"]["name"] for t in tools or []]}) as span:
            start = time.perf_counter()
            resp, used_id = self._converse_with_retries(model_id, kwargs)
            latency = time.perf_counter() - start
            result = self._result(role, used_id, resp, latency)
            span.update({"message": result.message, "stop_reason": result.stop_reason,
                         "usage_metadata": _usage(result)})
        self._record(step or role, result)
        return result

    @staticmethod
    def _result(role: str, used_id: str, resp: dict, latency: float) -> LLMResult:
        message = resp["output"]["message"]
        text = "".join(b["text"] for b in message.get("content", []) if "text" in b).strip()
        tool_uses = [b["toolUse"] for b in message.get("content", []) if "toolUse" in b]
        usage = resp.get("usage", {})
        in_tok, out_tok = usage.get("inputTokens", 0), usage.get("outputTokens", 0)

        return LLMResult(
            role=role,
            model_id=used_id,
            text=text,
            tool_uses=tool_uses,
            stop_reason=resp.get("stopReason", ""),
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=latency,
            cost_usd=estimate_cost(used_id, in_tok, out_tok),
            message=message,
        )

    def _converse_with_retries(self, model_id: str, kwargs: dict) -> tuple[dict, str]:
        candidates = [self._resolved.get(model_id, model_id)]
        if not candidates[0].startswith(_REGION_PREFIXES):
            candidates.append("us." + candidates[0])  # cross-region inference profile

        last_error: Exception | None = None
        for candidate in candidates:
            for attempt in range(self.max_retries):
                try:
                    resp = self._invoke(candidate, kwargs)
                    self._resolved[model_id] = candidate
                    return resp, candidate
                except _NETWORK_ERRORS as e:
                    last_error = e
                    if attempt < self.max_retries - 1:
                        time.sleep(min(2 ** attempt, 20))
                        continue
                    raise LLMError(f"{candidate}: network error: {e}") from e
                except ClientError as e:
                    code = e.response.get("Error", {}).get("Code", "")
                    msg = e.response.get("Error", {}).get("Message", "")
                    last_error = e
                    if code in _RETRYABLE and attempt < self.max_retries - 1:
                        time.sleep(min(2 ** attempt, 20))
                        continue
                    if code == "ValidationException" and "inference profile" in msg.lower():
                        break  # try the prefixed id
                    raise LLMError(f"{candidate}: {code}: {msg}") from e
        raise LLMError(f"{model_id}: all attempts failed: {last_error}")

    def record_usage(self, step: str, model_id: str, input_tokens: int, output_tokens: int,
                     latency_s: float = 0.0, stop_reason: str = "") -> LLMResult:
        """Log a call made outside this client (the LangChain agent) in the same totals and usage log."""
        r = LLMResult(role=step, model_id=model_id, text="", tool_uses=[], stop_reason=stop_reason,
                      input_tokens=input_tokens, output_tokens=output_tokens, latency_s=latency_s,
                      cost_usd=estimate_cost(model_id, input_tokens, output_tokens), message={})
        self._record(step, r)
        return r

    def _record(self, step: str, r: LLMResult) -> None:
        with self._lock:
            self.totals.add(step, r)
            if self.usage_log is None:
                return
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "run_id": self.run_id,
                "step": step,
                "role": r.role,
                "model_id": r.model_id,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cost_usd": r.cost_usd,
                "latency_s": round(r.latency_s, 3),
                "stop_reason": r.stop_reason,
            }
            with self.usage_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------ embeddings, rerank

    def invoke_json(self, model_id: str, body: dict, step: str, cost_usd: float | None = None) -> dict:
        """InvokeModel for non-chat models (embeddings, rerank), with the same retries and usage log.
        Input tokens come from Bedrock's response header when it sends one."""
        start = time.perf_counter()
        last: Exception | None = None
        attempts = max(self.max_retries, 12)  # small embedding calls get throttled in bursts
        for attempt in range(attempts):
            try:
                resp = self.client.invoke_model(modelId=model_id, body=json.dumps(body))
                break
            except _NETWORK_ERRORS as e:
                last = e
            except ClientError as e:
                last = e
                if e.response.get("Error", {}).get("Code", "") not in _RETRYABLE:
                    raise LLMError(f"{model_id}: {e}") from e
            if attempt < attempts - 1:
                # Jitter: parallel workers throttled together must not all retry at the same moment.
                time.sleep(min(2 ** attempt, 30) * random.uniform(0.5, 1.5))
        else:
            raise LLMError(f"{model_id}: all attempts failed: {last}")
        out = json.loads(resp["body"].read())
        headers = resp.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        in_tok = int(headers.get("x-amzn-bedrock-input-token-count", 0) or 0)
        cost = cost_usd if cost_usd is not None else estimate_cost(model_id, in_tok, 0)
        self._record(step, LLMResult(role=step, model_id=model_id, text="", tool_uses=[], stop_reason="",
                                     input_tokens=in_tok, output_tokens=0,
                                     latency_s=time.perf_counter() - start, cost_usd=cost, message={}))
        return out

    # ------------------------------------------------------------ structured output

    def call_json(
        self,
        role: str,
        system: str,
        prompt: str,
        schema: type[T],
        max_attempts: int = 3,
        step: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> T:
        """Ask for JSON matching `schema`; on parse/validation failure, show the
        model the error and ask again, up to max_attempts."""
        schema_text = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        full_system = (
            f"{system}\n\nReply with only one JSON value that matches this JSON Schema. "
            f"No prose, no code fences.\nSchema: {schema_text}"
        ).strip()
        messages: list[dict] = [{"role": "user", "content": [{"text": prompt}]}]

        last_error = ""
        for _ in range(max_attempts):
            r = self.call(role, full_system, messages, step=step, max_tokens=max_tokens,
                          temperature=temperature)
            if r.stop_reason == "max_tokens":
                # Asking again would hit the same limit: fail clearly instead.
                raise LLMError(f"{role}: reply cut off at the output limit "
                               f"({r.output_tokens} tokens). Raise max_tokens or send less input.")
            try:
                return schema.model_validate(extract_json(r.text))
            except (ValueError, ValidationError) as e:
                last_error = str(e)[:1500]
                messages.append({"role": "assistant", "content": [{"text": r.text or "(empty)"}]})
                messages.append({
                    "role": "user",
                    "content": [{"text": f"That reply was invalid: {last_error}\nReturn corrected JSON only."}],
                })
        raise LLMError(f"{role}: no valid {schema.__name__} after {max_attempts} attempts: {last_error}")
