import pytest

from app.config import load_settings, model_family
from app.schemas import Paper
from app.store import RunStore


def test_settings_from_files_and_env(tmp_path):
    (tmp_path / "bedrock.txt").write_text(
        "AWS_REGION=us-west-2\nBEDROCK_MODEL_ID=deepseek.v3.2\nBEDROCK_CHEAP_MODEL_ID=amazon.nova-lite-v1:0\n"
    )
    (tmp_path / ".env").write_text("AWS_REGION=eu-west-1\n")
    s = load_settings(root=tmp_path, environ={"MODEL_WRITE": "zai.glm-5"})
    assert s.region == "eu-west-1"  # .env beats bedrock.txt
    assert s.model_for("screen") == "amazon.nova-lite-v1:0"
    assert s.model_for("write") == "zai.glm-5"  # env beats files
    with pytest.raises(KeyError):
        s.model_for("nope")


def test_secrets_not_in_repr(tmp_path):
    s = load_settings(root=tmp_path, environ={"AWS_SECRET_ACCESS_KEY": "supersecret"})
    assert "supersecret" not in repr(s)


def test_verifier_must_differ_from_extractor(tmp_path):
    with pytest.raises(ValueError, match="same model family"):
        load_settings(root=tmp_path, environ={"MODEL_VERIFY": "us.deepseek.r1"})
    assert model_family("us.qwen.qwen3-next-80b-a3b") == "qwen"


def test_run_store_roundtrip(tmp_path):
    store = RunStore.create(tmp_path, "Does sleep improve motor skills?")
    assert store.run_id.endswith("does-sleep-improve-motor-skills")
    papers = [Paper(paper_id="P1", title="A"), Paper(paper_id="P2", title="B", year=2020)]
    store.save_models("papers", papers)
    assert RunStore(store.run_dir).load_models("papers", Paper) == papers
    assert store.load_models("claims", Paper) == []
    assert store.load_json("meta")["topic"].startswith("Does sleep")
    with pytest.raises(ValueError):
        store.save_json("../escape", {})
