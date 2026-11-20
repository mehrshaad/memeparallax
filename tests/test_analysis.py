from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import GROUP_CONDITIONS, SINGLE_READER_CONDITIONS

ROOT = Path(__file__).resolve().parent.parent
SIDES = ["israeli_jewish", "palestinian_muslim", "other_both"]
CACHES = {
    "maverick_single_reader": ("meta-llama_llama-4-maverick", SINGLE_READER_CONDITIONS),
    "maverick_groups": ("meta-llama_llama-4-maverick", GROUP_CONDITIONS),
    "claude_groups": ("anthropic_claude-sonnet-5.5", GROUP_CONDITIONS),
    "gemini_groups": ("google_gemini-3.8-flash", GROUP_CONDITIONS),
}


def _synthetic(tmp: Path) -> None:
    rng = np.random.default_rng(0)
    n_mis, n_conf, n_rest = 60, 15, 300
    mistakes = [f"a{i:04d}" for i in range(n_mis)]
    matched = [f"b{i:04d}" for i in range(n_mis)]
    conflict = [f"c{i:04d}" for i in range(n_conf)]
    rest = [f"d{i:04d}" for i in range(n_rest)]
    labelled = mistakes + matched + rest
    (tmp / "data" / "index").mkdir(parents=True)
    pd.DataFrame({"meme_id": labelled + conflict, "offensive": list(rng.integers(0, 2, len(labelled))) + [None] * n_conf}).to_csv(tmp / "data/index/polimeme.csv", index=False)
    refs = [f"ref{i}" for i in range(30)]
    pd.DataFrame({"meme_id": labelled, "ref_target": rng.choice(refs, len(labelled))}).to_csv(tmp / "data/meme_referents.csv", index=False)
    pd.DataFrame({"ref_target": refs, "side": [SIDES[i % 3] for i in range(30)], "note": ""}).to_csv(tmp / "data/target_side.csv", index=False)
    pd.DataFrame({"meme_id": mistakes + matched + conflict, "set": ["confident_mistake"] * n_mis + ["matched_correct"] * n_mis + ["conflicting_labels"] * n_conf,
                  "matched_to": [""] * n_mis + mistakes + [""] * n_conf}).to_csv(tmp / "data/study_sample.csv", index=False)
    for run, (slug, conditions) in CACHES.items():
        ids = labelled + conflict if run == "maverick_single_reader" else mistakes + matched + conflict
        path = tmp / "Results" / run / "api_responses_cache" / f"{slug}.jsonl"
        path.parent.mkdir(parents=True)
        with path.open("w", encoding="utf-8") as f:
            for m in ids:
                for c in conditions:
                    label = "Offensive" if rng.random() < 0.5 else "Non_Offensive"
                    f.write(json.dumps({"run_name": run, "meme_id": m, "condition": c, "status": "ok", "pred_offensive": label, "rationale": "as this reader would see it"}) + "\n")


def test_analysis_runs_on_synthetic_caches(tmp_path):
    _synthetic(tmp_path)
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "analysis.py")], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    md = (tmp_path / "Results/analysis/extra_analysis.md").read_text(encoding="utf-8")
    assert "## 1. Numbers in the paper" in md and "Each wording as its own single reader" in md
    result = json.loads((tmp_path / "Results/analysis/extra_analysis.json").read_text(encoding="utf-8"))
    assert result["health"]["Claude"]["health"]["calls"] == 135 * 12


def test_analysis_from_labels_matches_cache_run(tmp_path):
    _synthetic(tmp_path)
    rows = []
    for run, (slug, _) in CACHES.items():
        for line in (tmp_path / "Results" / run / "api_responses_cache" / f"{slug}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.append({"meme_id": r["meme_id"], "preset": run, "condition": r["condition"], "predicted_offensive": int(r["pred_offensive"] == "Offensive")})
    (tmp_path / "data" / "predictions").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "data/predictions/labels.csv", index=False)
    script = str(ROOT / "scripts" / "analysis.py")
    assert subprocess.run([sys.executable, script], cwd=tmp_path, capture_output=True).returncode == 0
    from_cache = (tmp_path / "Results/analysis/extra_analysis.md").read_text(encoding="utf-8")
    proc = subprocess.run([sys.executable, script, "--from-labels"], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    from_labels = (tmp_path / "Results/analysis/extra_analysis.md").read_text(encoding="utf-8")
    cut = "Rationale mentions the reader"
    assert from_labels.split(cut)[0] == from_cache.split(cut)[0] and "Not computed" in from_labels
    assert from_labels.split("## 5.")[1] == from_cache.split("## 5.")[1]
