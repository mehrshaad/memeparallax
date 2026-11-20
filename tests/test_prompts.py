from __future__ import annotations

import json
from pathlib import Path

import prism.runner as runner_module
from config import RUN_PRESETS
from prism.cache import request_key
from prism.dataset import Meme
from prism.prompts import build_messages, load_prompt
from prism.runner import Runner, plan_jobs
from prism.settings import load_config

FIXTURE = Path(__file__).parent / "fixtures" / "request_keys.json"
IMAGE = "data:image/jpeg;base64,ZmFrZSBpbWFnZQ=="
MEMES = [
    Meme(meme_id="k1", image_path="x/k1.jpg", offensive_label_raw="Non_Offensive", offensive=0, direction="", target=""),
    Meme(meme_id="k2", image_path="x/k2.jpg", offensive_label_raw="Offensive/Undirected", offensive=1, direction="Undirected", target=""),
]
CLOSING = {"type": "text", "text": load_prompt("classifier_closing")}


def _keys(cfg, monkeypatch) -> list[dict]:
    monkeypatch.setattr(runner_module, "image_data_url", lambda *a, **k: IMAGE)
    runner = Runner(cfg, None, None)
    rows = [{"meme_id": j.meme.meme_id, "condition": j.condition, "key": request_key(j.model.id, j.model.provider, runner._build_messages(j), runner._request_params(j))}
            for j in plan_jobs(MEMES, cfg)]
    return sorted(rows, key=lambda r: (r["meme_id"], r["condition"]))


def test_request_keys_match_the_paper_runs(monkeypatch):
    """The fixture holds the request keys of the code that produced the paper's runs: same prompts, parameters and providers."""
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert set(expected) == set(RUN_PRESETS)
    for preset, rows in expected.items():
        assert _keys(load_config(preset), monkeypatch) == rows, preset


def test_no_audience_is_image_and_closing_only():
    parts = build_messages("no_audience", IMAGE)[1]["content"]
    assert parts == [{"type": "image_url", "image_url": {"url": IMAGE}}, CLOSING]


def test_reader_block_between_image_and_closing():
    parts = build_messages("reader_palestinian_sympathy", IMAGE)[1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text", "text"] and parts[2] == CLOSING
    assert "Their answer: mostly with the Palestinians. Label the meme" in parts[1]["text"] and "{" not in parts[1]["text"]
    assert parts[1]["text"] == build_messages("palestinian_group_pass_1", IMAGE)[1]["content"][1]["text"]


def test_group_presets_three_wordings_twelve_distinct_keys(monkeypatch):
    for preset in ("maverick_groups", "claude_groups", "gemini_groups"):
        cfg = load_config(preset)
        assert len(cfg.conditions) == 12 and cfg.generation.temperature == 1.0 and cfg.include_conflict
        texts = {c: build_messages(c, IMAGE)[1]["content"][1]["text"] for c in cfg.conditions}
        assert len(set(texts.values())) == 10
        assert len({r["key"] for r in _keys(cfg, monkeypatch)}) == 12  # both test memes share one image, so 12 keys
    assert load_config("gemini_groups").generation.max_tokens == 4000 and load_config("maverick_single_reader").generation.temperature == 0
