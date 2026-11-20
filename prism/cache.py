from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path


def _redact_images(obj):
    if isinstance(obj, dict):
        if obj.get("type") == "image_url" and "image_url" in obj:
            url = obj["image_url"].get("url", "")
            return {"type": "image_url", "image_url": {"url": hashlib.sha256(url.encode()).hexdigest()}}
        return {k: _redact_images(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_images(v) for v in obj]
    return obj


def request_key(model: str, provider: dict | None, messages: list, params: dict) -> str:
    payload = {"model": model, "provider": provider, "messages": _redact_images(messages), "params": params}
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class JsonlStore:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def keys(self, skip_statuses: frozenset[str] = frozenset()) -> set[str]:
        if not self.path.exists():
            return set()
        with self.path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return {r["key"] for r in rows if r.get("status") not in skip_statuses}

    def append(self, row: dict) -> None:
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
