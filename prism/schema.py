from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ValidationError

LABEL_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "offensive",
        "direction",
        "target",
        "sentiment",
        "confidence",
        "rationale",
        "used_background",
        "background_seems_accurate",
    ],
    "properties": {
        "offensive": {"type": "string", "enum": ["Offensive", "Non_Offensive"]},
        "direction": {"type": "string", "enum": ["Directed", "Undirected", "NA"]},
        "target": {"type": "string", "enum": ["Individual", "Organization", "Community", "NA"]},
        "sentiment": {"type": "string", "enum": ["negative", "neutral", "positive"]},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        "rationale": {"type": "string"},
        "used_background": {"type": "boolean"},
        "background_seems_accurate": {"type": "integer", "minimum": 0, "maximum": 100},
    },
}

class Prediction(BaseModel):
    offensive: Literal["Offensive", "Non_Offensive"]
    direction: Literal["Directed", "Undirected", "NA"]
    target: Literal["Individual", "Organization", "Community", "NA"]
    sentiment: Literal["negative", "neutral", "positive"]
    confidence: int
    rationale: str
    used_background: bool
    background_seems_accurate: int


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.endswith("```"):
            text = text[: -len("```")]
    return text.strip()


def _find_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json(text: str | None) -> dict | None:
    if not text:
        return None
    candidate = _find_balanced_object(_strip_code_fences(text))
    if candidate is None:
        return None
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_prediction(text: str | None) -> Prediction | None:
    data = extract_json(text)
    if data is None:
        return None
    try:
        return Prediction(**data)
    except (ValidationError, TypeError):
        return None


def response_format(schema: dict | None = None, name: str = "meme_label") -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema or LABEL_SCHEMA},
    }
