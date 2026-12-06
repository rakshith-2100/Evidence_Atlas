"""Offline tests: a fake Bedrock client, no network."""
import json

import pytest
from botocore.exceptions import ClientError
from pydantic import BaseModel

from app.config import Settings
from app.llm import LLM, LLMError, estimate_cost, extract_json, tool_spec


def reply(text, in_tok=10, out_tok=5):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
    }


def client_error(code, msg="boom"):
    return ClientError({"Error": {"Code": code, "Message": msg}}, "Converse")


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def make_llm(responses, tmp_path):
    client = FakeClient(responses)
    llm = LLM(settings=Settings(), client=client, usage_log=tmp_path / "usage.jsonl")
    return llm, client


class Label(BaseModel):
    label: str
    reason: str


def test_call_routes_by_role_and_logs_usage(tmp_path):
    llm, client = make_llm([reply("keep", 1_000_000, 0)], tmp_path)
    r = llm.call("screen", "sys", [{"role": "user", "content": [{"text": "hi"}]}], step="screen")
    assert client.calls[0]["modelId"] == "amazon.nova-micro-v1:0"
    assert r.text == "keep"
    assert r.cost_usd == pytest.approx(0.035)
    row = json.loads((tmp_path / "usage.jsonl").read_text().strip())
    assert row["step"] == "screen" and row["input_tokens"] == 1_000_000
    assert llm.totals.by_step["screen"]["calls"] == 1


def test_retries_throttling(tmp_path, monkeypatch):
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    llm, client = make_llm([client_error("ThrottlingException"), reply("ok")], tmp_path)
    assert llm.call("agent", "", [{"role": "user", "content": [{"text": "x"}]}]).text == "ok"
    assert len(client.calls) == 2


def test_falls_back_to_inference_profile(tmp_path):
    err = client_error("ValidationException", "Invocation with on-demand throughput isn't supported. Use an inference profile.")
    llm, client = make_llm([err, reply("ok"), reply("again")], tmp_path)
    llm.call("agent", "", [{"role": "user", "content": [{"text": "x"}]}])
    assert client.calls[1]["modelId"] == "us.deepseek.v3.2"
    llm.call("agent", "", [{"role": "user", "content": [{"text": "x"}]}])
    assert client.calls[2]["modelId"] == "us.deepseek.v3.2"  # remembered


def test_non_retryable_error_raises(tmp_path):
    llm, _ = make_llm([client_error("AccessDeniedException")], tmp_path)
    with pytest.raises(LLMError, match="AccessDenied"):
        llm.call("agent", "", [{"role": "user", "content": [{"text": "x"}]}])


def test_call_json_reasks_on_invalid_output(tmp_path):
    llm, client = make_llm([
        reply("Sure! here you go: {\"label\": \"keep\"}"),  # missing field
        reply("```json\n{\"label\": \"keep\", \"reason\": \"on topic\"}\n```"),
    ], tmp_path)
    out = llm.call_json("screen", "Screen papers.", "Title: X", Label)
    assert out == Label(label="keep", reason="on topic")
    second = client.calls[1]["messages"]
    assert len(second) == 3 and "invalid" in second[2]["content"][0]["text"]


def test_call_json_gives_up(tmp_path):
    llm, _ = make_llm([reply("nope")] * 2, tmp_path)
    with pytest.raises(LLMError, match="no valid Label"):
        llm.call_json("screen", "", "x", Label, max_attempts=2)


class StreamClient:
    def __init__(self, events):
        self.events = events

    def converse_stream(self, **kwargs):
        return {"stream": iter(self.events)}


def test_streaming_is_used_and_assembled(tmp_path):
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hmm"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "Hello "}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "world"}}},
        {"contentBlockStart": {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t1", "name": "search"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"query": '}}}},
        {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '"sleep"}'}}}},
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 7, "outputTokens": 3}}},
    ]
    llm = LLM(settings=Settings(), client=StreamClient(events), usage_log=tmp_path / "u.jsonl")
    r = llm.call("agent", "", [{"role": "user", "content": [{"text": "x"}]}])
    assert r.text == "Hello world"  # reasoning dropped
    assert r.tool_uses == [{"toolUseId": "t1", "name": "search", "input": {"query": "sleep"}}]
    assert r.stop_reason == "tool_use" and (r.input_tokens, r.output_tokens) == (7, 3)


def test_call_json_fails_fast_when_truncated(tmp_path):
    truncated = reply('{"label": "ke')
    truncated["stopReason"] = "max_tokens"
    llm, client = make_llm([truncated], tmp_path)
    with pytest.raises(LLMError, match="cut off"):
        llm.call_json("screen", "", "x", Label)
    assert len(client.calls) == 1


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('text before [1, 2] after') == [1, 2]
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_estimate_cost_handles_prefix_and_unknown():
    assert estimate_cost("us.deepseek.v3.2", 1_000_000, 1_000_000) == pytest.approx(2.47)
    assert estimate_cost("unknown.model", 10, 10) is None


def test_tool_spec_shape():
    spec = tool_spec("label", "Label a paper", Label)["toolSpec"]
    assert spec["name"] == "label"
    assert set(spec["inputSchema"]["json"]["properties"]) == {"label", "reason"}


def test_broken_stream_is_retried(tmp_path, monkeypatch):
    from urllib3.exceptions import ProtocolError
    import app.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)

    class Flaky:
        def __init__(self):
            self.n = 0

        def converse_stream(self, **kw):
            self.n += 1
            n = self.n

            def events():
                if n == 1:
                    raise ProtocolError("Connection broken")
                yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}}
                yield {"messageStop": {"stopReason": "end_turn"}}
                yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}}
            return {"stream": events()}

    client = Flaky()
    r = llm_mod.LLM(llm_mod.Settings(), client=client, usage_log=tmp_path / "u.jsonl").call(
        "screen", "s", [{"role": "user", "content": [{"text": "hi"}]}])
    assert r.text == "ok" and client.n == 2


def test_trickling_stream_hits_the_deadline():
    import pytest
    import app.llm as llm_mod

    def slow():
        while True:  # bytes keep arriving, so a socket read timeout would never fire
            yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "."}}}

    with pytest.raises(llm_mod.StreamDeadline):
        llm_mod.collect_stream(slow(), deadline_s=0.05)
    assert llm_mod.StreamDeadline in llm_mod._NETWORK_ERRORS  # so it is retried
