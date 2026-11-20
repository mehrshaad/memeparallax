from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

import main
from prism.dataset import build_index, load_index

LABELS = ["Non_Offensive", "Offensive/Directed/Community", "Offensive/Undirected"]


def _tree(root: Path) -> Path:
    base = root / "Israel Palestine memes" / "offensive_content" / "offensive_images"
    for i, label in enumerate(LABELS):
        (base / label).mkdir(parents=True)
        for k in range(2):
            Image.new("RGB", (30, 20), color=(i * 60 + k, 10, 10)).save(base / label / f"m{i}{k}.png")
    Image.new("RGB", (30, 20), color=(0, 10, 10)).save(base / LABELS[0] / "copy.png")  # same image, same label
    Image.new("RGB", (30, 20), color=(1, 10, 10)).save(base / LABELS[1] / "conflict.png")  # same image as m01, other label
    return root


def test_build_and_load_index(tmp_path):
    out = tmp_path / "index.csv"
    build_index(str(_tree(tmp_path / "PoliMeme")), str(out))
    labelled = load_index(str(out))
    every = load_index(str(out), include_conflict=True)
    assert len(labelled) == 5 and len(every) == 6
    blank = [m for m in every if m.offensive is None]
    assert len(blank) == 1 and blank[0].offensive_label_raw == ""
    assert sorted(m.offensive for m in labelled) == [0, 1, 1, 1, 1]


def test_dry_run_needs_no_key_and_counts_calls(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("prism.settings.load_dotenv", lambda: None)
    out = tmp_path / "index.csv"
    build_index(str(_tree(tmp_path / "PoliMeme")), str(out))
    ids = tmp_path / "ids.jsonl"
    ids.write_text("".join(json.dumps({"meme_id": m.meme_id}) + "\n" for m in load_index(str(out), include_conflict=True)), encoding="utf-8")
    sets = [f"paths.index_csv={out}", f"paths.meme_ids={ids}", f"paths.image_cache_dir={tmp_path / 'img'}", f"paths.api_cache_dir={tmp_path / 'cache'}"]
    args = ["run", "--run", "claude_groups", "--dry-run"] + [x for s in sets for x in ("--set", s)]
    assert main.main(args) == 0
    assert "dry run: 72 calls to make, estimated $0.48" in capsys.readouterr().out
