from __future__ import annotations

from pathlib import Path

from config import CONDITIONS_MAP, PROMPTS_MAP

_ROOT = Path(__file__).resolve().parent.parent


def load_prompt(name: str) -> str:
    text = (_ROOT / PROMPTS_MAP[name]).read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def build_messages(condition: str, image_url: str, system_prompt: str = "classifier_system") -> list[dict]:
    """Image-only prompt: the meme image, the reader block (if the condition has one), the closing line."""
    parts: list[dict] = [{"type": "image_url", "image_url": {"url": image_url}}]
    settings = CONDITIONS_MAP[condition]
    if settings.get("audience") is not None:
        audience_prompt = load_prompt(settings.get("audience_prompt", "classifier_audience"))
        parts.append({"type": "text", "text": audience_prompt.format(sympathy=settings["audience"])})
    parts.append({"type": "text", "text": load_prompt("classifier_closing")})
    return [
        {"role": "system", "content": load_prompt(system_prompt)},
        {"role": "user", "content": parts},
    ]
